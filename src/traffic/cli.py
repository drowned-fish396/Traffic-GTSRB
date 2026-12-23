"""Load only the selected command's dependencies (ONNX deployment needs no PaddlePaddle)."""

import argparse
from importlib import import_module

COMMANDS = {
    "prepare": ("data.prepare", "Build the GTSRB cache"),
    "train": ("training.train", "Train one experiment or run --smoke"),
    "run": ("experiments.runner", "Run a matrix and select on validation data"),
    "select": ("experiments.selection", "Rank configurations by validation accuracy"),
    "evaluate": ("evaluation.evaluate", "Evaluate the selected seeds once"),
    "report": ("reporting.model_doc", "Write model or dataset reports"),
    "compare": ("reporting.compare", "Select a default model and compare results"),
    "package": ("deployment.package_models", "Validate and publish selected weights"),
    "export": ("deployment.export_onnx", "Export and validate ONNX models"),
    "predict": ("inference.predict", "Classify images"),
    "web": ("demo.web_demo", "Serve the ONNX demo locally"),
    "demo": ("demo.demo_compare", "Render side-by-side predictions"),
}


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="traffic",
        description="GTSRB",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(f"{name:12}{help_text}" for name, (_, help_text) in COMMANDS.items()),
    )
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("args", nargs=argparse.REMAINDER)
    options = parser.parse_args(argv)
    command = options.command
    module, description = COMMANDS[command]
    no_args = command in {"compare", "web", "demo", "package", "export"}
    if no_args:
        argparse.ArgumentParser(prog=f"traffic {command}", description=description).parse_args(options.args)
    try:
        target = import_module(f"traffic.{module}")
        if command == "compare":
            from traffic.experiments.selection import select_default

            selection = select_default()
            target.render(selection)
            print("default model:", selection["default_model"])
        elif no_args:
            target.main()
        else:
            target.main(options.args)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
