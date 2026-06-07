import json
import os
import random
import re
import shlex
import subprocess
import tempfile
import time

from PIL import Image


class OpenHarmonyDevice:
    def __init__(
        self,
        serial="dd011a41443631413010125003d8ac00",
        hdc_path="hdc",
        remote_tmp_dir="/data/local/tmp",
        default_swipe_velocity=1000,
        device_wait_time=0.5,
        swipe_v_start=0.3,
        swipe_v_end=0.7,
        swipe_h_start=0.3,
        swipe_h_end=0.7,
    ):
        self.serial = serial
        self.hdc_path = hdc_path
        self.remote_tmp_dir = remote_tmp_dir
        self.default_swipe_velocity = default_swipe_velocity
        self.device_wait_time = device_wait_time
        self.swipe_v_start = swipe_v_start
        self.swipe_v_end = swipe_v_end
        self.swipe_h_start = swipe_h_start
        self.swipe_h_end = swipe_h_end
        self.last_click = None
        self.screen_size = None
        self.app_package_names = {
            # 核心系统 GUI 应用
            "设置": "com.ohos.settings",
            "文件管理器": "com.ohos.UserFile.ExternalFileManager",
            "文件选择器": "com.ohos.filepicker",
            "相机": "com.ohos.camera",
            "图库/相册": "com.ohos.photos",
            "备忘录": "com.ohos.note",
            "通话界面": "com.ohos.callui",
            "联系人": "com.ohos.contacts",
            "信息/短信": "com.ohos.mms",

            # 性能测试工具 GUI
            "SmartPerf性能工具": "com.ohos.smartperf",
            
            # 官方示例 Demo GUI
            "分布式计算器": "ohos.samples.distributedcalc",
            "分布式音乐播放器": "ohos.samples.distributedmusicplayer",
            "ArkTS时钟": "ohos.samples.etsclock"
        }
        self.app_ability_names = {
            "com.ohos.settings": "EntryAbility"
        }
        self._ensure_target_device()

    def _hdc_base_args(self):
        args = [self.hdc_path]
        if self.serial:
            args.extend(["-t", self.serial])
        return args

    def _run_hdc(self, args, timeout=30, check=True):
        result = subprocess.run(
            self._hdc_base_args() + args,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if check and result.returncode != 0:
            raise RuntimeError(
                f"HDC command failed: {' '.join(self._hdc_base_args() + args)}\nstdout: {result.stdout}\nstderr: {result.stderr}"
            )
        return result

    def _shell(self, command, timeout=30, check=True):
        return self._run_hdc(["shell", command], timeout=timeout, check=check)

    def _file_recv(self, remote_path, local_path):
        return self._run_hdc(["file", "recv", remote_path, os.path.abspath(local_path)])

    def _remote_temp_path(self, suffix):
        filename = f"mobiagent_{int(time.time() * 1000)}_{random.randint(1000, 9999)}{suffix}"
        return f"{self.remote_tmp_dir.rstrip('/')}/{filename}"

    def _cleanup_remote(self, remote_path):
        try:
            self._shell(f"rm -f {shlex.quote(remote_path)}", check=False)
        except Exception:
            pass

    def _ensure_target_device(self):
        result = subprocess.run(
            [self.hdc_path, "list", "targets"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode != 0:
            raise RuntimeError(f"Failed to list HDC targets: {result.stderr or result.stdout}")

        targets = [line.strip() for line in result.stdout.splitlines() if line.strip() and "Empty" not in line]
        if not targets:
            raise RuntimeError("No OpenHarmony device found via hdc list targets")
        if self.serial:
            if self.serial not in targets:
                raise RuntimeError(f"Configured device serial '{self.serial}' not found in hdc targets: {targets}")
            return
        if len(targets) > 1:
            raise RuntimeError(f"Multiple HDC targets detected {targets}, please specify --device_serial")
        self.serial = targets[0]

    def _ensure_screen_size(self):
        if self.screen_size:
            return self.screen_size
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as temp_file:
            temp_path = temp_file.name
        try:
            self.screenshot(temp_path)
            with Image.open(temp_path) as img:
                self.screen_size = img.size
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)
        return self.screen_size

    def _extract_json_candidate(self, output):
        start = output.find("{")
        end = output.rfind("}")
        if start != -1 and end != -1 and end > start:
            return output[start:end + 1]
        return None

    def _extract_candidate_abilities(self, package_name):
        candidates = []
        if package_name in self.app_ability_names:
            candidates.append(self.app_ability_names[package_name])

        result = self._shell(f"bm dump -n {shlex.quote(package_name)}", check=False)
        output = (result.stdout or "") + "\n" + (result.stderr or "")
        json_candidate = self._extract_json_candidate(output)
        parsed = None
        if json_candidate:
            try:
                parsed = json.loads(json_candidate)
            except Exception:
                parsed = None

        def add_candidate(value):
            if isinstance(value, str) and value and value not in candidates:
                candidates.append(value)

        if isinstance(parsed, dict):
            add_candidate(parsed.get("mainAbility"))
            add_candidate(parsed.get("mainElement"))
            for module in parsed.get("hapModuleInfos", []) or []:
                if not isinstance(module, dict):
                    continue
                add_candidate(module.get("mainAbility"))
                for ability_info in module.get("abilityInfos", []) or []:
                    if isinstance(ability_info, dict):
                        add_candidate(ability_info.get("name"))

        patterns = [
            r'"mainAbility"\s*:\s*"([^"]+)"',
            r'"mainElement"\s*:\s*"([^"]+)"',
            r'mainAbility\s*[:=]\s*([A-Za-z0-9_./]+)',
            r'mainElement\s*[:=]\s*([A-Za-z0-9_./]+)',
        ]
        for pattern in patterns:
            for match in re.findall(pattern, output):
                add_candidate(match)

        for fallback in [
            "EntryAbility",
            "MainAbility",
            f"{package_name}.EntryAbility",
            f"{package_name}.MainAbility",
        ]:
            add_candidate(fallback)
        return candidates

    def _split_package_and_ability(self, package_name):
        if "/" in package_name:
            bundle, ability = package_name.split("/", 1)
            return bundle, ability
        if ":" in package_name:
            bundle, ability = package_name.split(":", 1)
            return bundle, ability
        return package_name, None

    def start_app(self, app):
        package_name = self.app_package_names.get(app)
        if not package_name:
            raise ValueError(f"App '{app}' is not registered with a package name.")
        self.app_start(package_name)

    def app_start(self, package_name):
        bundle_name, explicit_ability = self._split_package_and_ability(package_name)
        candidates = [explicit_ability] if explicit_ability else self._extract_candidate_abilities(bundle_name)

        try:
            self.app_stop(bundle_name)
        except Exception:
            pass

        attempted = []
        for ability in [candidate for candidate in candidates if candidate]:
            attempted.append(ability)
            command = f"aa start -b {shlex.quote(bundle_name)} -a {shlex.quote(ability)}"
            result = self._shell(command, check=False)
            if result.returncode == 0 and "error" not in (result.stdout or "").lower():
                time.sleep(1.5)
                return

        fallback_command = f"aa start -b {shlex.quote(bundle_name)}"
        fallback_result = self._shell(fallback_command, check=False)
        if fallback_result.returncode == 0 and "error" not in (fallback_result.stdout or "").lower():
            time.sleep(1.5)
            return

        raise RuntimeError(
            f"Failed to start OpenHarmony app '{bundle_name}'. Tried abilities: {attempted}. "
            f"stdout: {fallback_result.stdout} stderr: {fallback_result.stderr}"
        )

    def app_stop(self, package_name):
        bundle_name, _ = self._split_package_and_ability(package_name)
        result = self._shell(f"aa force-stop {shlex.quote(bundle_name)}", check=False)
        if result.returncode != 0:
            result = self._shell(f"aa force-stop -b {shlex.quote(bundle_name)}", check=False)
        return result

    def screenshot(self, path):
        remote_path = self._remote_temp_path(".png")
        try:
            self._shell(f"uitest screenCap -p {shlex.quote(remote_path)}")
            self._file_recv(remote_path, path)
            with Image.open(path) as img:
                self.screen_size = img.size
        finally:
            self._cleanup_remote(remote_path)

    def click(self, x, y):
        x = int(x)
        y = int(y)
        self._shell(f"uitest uiInput click {x} {y}")
        self.last_click = (x, y)
        time.sleep(self.device_wait_time)

    def input(self, text):
        if self.last_click:
            x, y = self.last_click
        else:
            width, height = self._ensure_screen_size()
            x, y = width // 2, height // 2
        escaped_text = shlex.quote(str(text))
        self._shell(f"uitest uiInput inputText {int(x)} {int(y)} {escaped_text}")
        time.sleep(self.device_wait_time)

    def swipe(self, direction, _scale=0.5):
        _ = _scale
        width, height = self._ensure_screen_size()
        if direction.lower() == "up":
            self.swipe_with_coords(width * 0.5, height * self.swipe_v_end, width * 0.5, height * self.swipe_v_start)
        elif direction.lower() == "down":
            self.swipe_with_coords(width * 0.5, height * self.swipe_v_start, width * 0.5, height * self.swipe_v_end)
        elif direction.lower() == "left":
            self.swipe_with_coords(width * self.swipe_h_end, height * 0.5, width * self.swipe_h_start, height * 0.5)
        elif direction.lower() == "right":
            self.swipe_with_coords(width * self.swipe_h_start, height * 0.5, width * self.swipe_h_end, height * 0.5)

    def swipe_with_coords(self, start_x, start_y, end_x, end_y):
        self._shell(
            f"uitest uiInput swipe {int(start_x)} {int(start_y)} {int(end_x)} {int(end_y)} {self.default_swipe_velocity}"
        )
        time.sleep(self.device_wait_time)

    def keyevent(self, key):
        if hasattr(key, "value"):
            key = key.value
        if isinstance(key, str):
            normalized_key = {
                "back": "Back",
                "home": "Home",
                "power": "Power",
                "keycode_back": "Back",
                "keycode_home": "Home",
                "keycode_power": "Power",
            }.get(key.lower(), key)
        else:
            normalized_key = str(key)
        self._shell(f"uitest uiInput keyEvent {normalized_key}")
        time.sleep(self.device_wait_time)

    def dump_hierarchy(self):
        remote_path = self._remote_temp_path(".json")
        local_path = None
        try:
            result = self._shell(f"uitest dumpLayout -p {shlex.quote(remote_path)} -a", check=False)
            if result.returncode != 0:
                self._shell(f"uitest dumpLayout -p {shlex.quote(remote_path)}")

            with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as temp_file:
                local_path = temp_file.name
            self._file_recv(remote_path, local_path)
            with open(local_path, "r", encoding="utf-8") as file:
                content = file.read()
            try:
                return json.loads(content)
            except Exception:
                return content
        finally:
            self._cleanup_remote(remote_path)
            if local_path and os.path.exists(local_path):
                os.remove(local_path)
