import argparse
import importlib.util
import json
from pathlib import Path


def load_openharmony_device_class():
    adapter_path = Path(__file__).resolve().parent.parent / "openharmony_device.py"
    spec = importlib.util.spec_from_file_location("csdi_openharmony_device", adapter_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load OpenHarmony adapter from {adapter_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.OpenHarmonyDevice


OpenHarmonyDevice = load_openharmony_device_class()


def build_parser():
    parser = argparse.ArgumentParser(
        description="Manual CLI for testing OpenHarmonyDevice interface",
        epilog=(
            "Examples:\n"
            "  python manual_openharmony_device_test.py info\n"
            "  python manual_openharmony_device_test.py apps\n"
            "  python manual_openharmony_device_test.py screenshot --path ./shot.png\n"
            "  python manual_openharmony_device_test.py dump --path ./layout.json\n"
            "  python manual_openharmony_device_test.py click 360 640\n"
            "  python manual_openharmony_device_test.py click-input 360 640 静音\n"
            "  python manual_openharmony_device_test.py input 静音\n"
            "  python manual_openharmony_device_test.py swipe up\n"
            "  python manual_openharmony_device_test.py swipe-coords 360 1000 360 300\n"
            "  python manual_openharmony_device_test.py key Back\n"
            "  python manual_openharmony_device_test.py start-app 设置\n"
            "  python manual_openharmony_device_test.py start-package com.ohos.settings\n"
            "  python manual_openharmony_device_test.py stop-package com.ohos.settings"
        ),
        formatter_class=argparse.RawTextHelpFormatter,
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("info", help="Show connected device info")
    subparsers.add_parser("apps", help="List built-in app name to package mapping")

    screenshot_parser = subparsers.add_parser("screenshot", help="Capture a screenshot")
    screenshot_parser.add_argument("--path", default="openharmony_test_screenshot.png", help="Output image path")

    dump_parser = subparsers.add_parser("dump", help="Dump UI hierarchy")
    dump_parser.add_argument("--path", default="openharmony_test_layout.json", help="Output json/text path")

    click_parser = subparsers.add_parser("click", help="Click absolute coordinates")
    click_parser.add_argument("x", type=int)
    click_parser.add_argument("y", type=int)

    click_input_parser = subparsers.add_parser("click-input", help="Click coordinates then input text")
    click_input_parser.add_argument("x", type=int)
    click_input_parser.add_argument("y", type=int)
    click_input_parser.add_argument("text")

    input_parser = subparsers.add_parser("input", help="Input text using last click or screen center")
    input_parser.add_argument("text")

    swipe_parser = subparsers.add_parser("swipe", help="Swipe by direction")
    swipe_parser.add_argument("direction", choices=["up", "down", "left", "right", "UP", "DOWN", "LEFT", "RIGHT"])

    swipe_coords_parser = subparsers.add_parser("swipe-coords", help="Swipe absolute coordinates")
    swipe_coords_parser.add_argument("start_x", type=int)
    swipe_coords_parser.add_argument("start_y", type=int)
    swipe_coords_parser.add_argument("end_x", type=int)
    swipe_coords_parser.add_argument("end_y", type=int)

    key_parser = subparsers.add_parser("key", help="Send a key event")
    key_parser.add_argument("key", help="Back/Home/Power or numeric keycode")

    start_app_parser = subparsers.add_parser("start-app", help="Start app by mapped display name")
    start_app_parser.add_argument("app_name")

    start_package_parser = subparsers.add_parser("start-package", help="Start app by package or package/ability")
    start_package_parser.add_argument("package_name")

    stop_package_parser = subparsers.add_parser("stop-package", help="Stop app by package")
    stop_package_parser.add_argument("package_name")

    return parser


def save_dump_result(path, hierarchy):
    output_path = Path(path).resolve()
    if isinstance(hierarchy, (dict, list)):
        output_path.write_text(json.dumps(hierarchy, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        output_path.write_text(str(hierarchy), encoding="utf-8")
    return output_path


def main():
    parser = build_parser()
    args = parser.parse_args()
    device = OpenHarmonyDevice()

    if args.command == "info":
        print(json.dumps({
            "serial": device.serial,
            "remote_tmp_dir": device.remote_tmp_dir,
            "default_swipe_velocity": device.default_swipe_velocity,
            "mapped_app_count": len(device.app_package_names),
        }, ensure_ascii=False, indent=2))
        return

    if args.command == "apps":
        print(json.dumps(device.app_package_names, ensure_ascii=False, indent=2))
        return

    if args.command == "screenshot":
        output_path = Path(args.path).resolve()
        device.screenshot(str(output_path))
        print(f"Screenshot saved to: {output_path}")
        return

    if args.command == "dump":
        hierarchy = device.dump_hierarchy()
        output_path = save_dump_result(args.path, hierarchy)
        print(f"Hierarchy saved to: {output_path}")
        return

    if args.command == "click":
        device.click(args.x, args.y)
        print(f"Clicked: ({args.x}, {args.y})")
        return

    if args.command == "click-input":
        device.click(args.x, args.y)
        device.input(args.text)
        print(f"Clicked: ({args.x}, {args.y}) and input text: {args.text}")
        return

    if args.command == "input":
        device.input(args.text)
        print(f"Input text: {args.text}")
        return

    if args.command == "swipe":
        device.swipe(args.direction)
        print(f"Swiped direction: {args.direction}")
        return

    if args.command == "swipe-coords":
        device.swipe_with_coords(args.start_x, args.start_y, args.end_x, args.end_y)
        print(
            f"Swiped coordinates: ({args.start_x}, {args.start_y}) -> ({args.end_x}, {args.end_y})"
        )
        return

    if args.command == "key":
        key = int(args.key) if args.key.isdigit() else args.key
        device.keyevent(key)
        print(f"Sent key event: {args.key}")
        return

    if args.command == "start-app":
        device.start_app(args.app_name)
        print(f"Started app by name: {args.app_name}")
        return

    if args.command == "start-package":
        device.app_start(args.package_name)
        print(f"Started package: {args.package_name}")
        return

    if args.command == "stop-package":
        device.app_stop(args.package_name)
        print(f"Stopped package: {args.package_name}")
        return

    parser.error(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
