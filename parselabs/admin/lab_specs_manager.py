#!/usr/bin/env python3
"""
Lab Specifications Manager - Consolidated utility for managing lab_specs.json.

This script combines multiple lab spec maintenance operations:
  - sort: Sort lab_specs.json alphabetically by lab name
  - fix-encoding: Convert Unicode escape sequences to UTF-8 characters
  - build-conversions: Generate unit conversion factors from extracted data
  - build-ranges: Generate evidence-based optimal ranges using LLM

Usage:
    parselabs admin lab-specs <command> [options]

Commands:
    sort                    Sort lab_specs.json alphabetically
    fix-encoding            Fix Unicode encoding in lab_specs.json
    build-conversions       Build conversion factors from output/all.csv
    build-ranges            Build evidence-based optimal ranges using LLM

Examples:
    parselabs admin lab-specs sort
    parselabs admin lab-specs fix-encoding
    parselabs admin lab-specs build-conversions
    parselabs admin lab-specs build-ranges
"""

import argparse
import concurrent.futures
import csv
import json
import logging
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

from parselabs.agentbridge import DEFAULT_MODEL_ID
from parselabs.agentbridge import model_id as gateway_model
from parselabs.exceptions import ConfigurationError
from parselabs.paths import get_lab_specs_path, get_prompts_dir, get_source_lab_specs_path
from parselabs.runtime import RuntimeContext

logger = logging.getLogger(__name__)

LAB_SPECS_PATH = get_lab_specs_path()
TEMP_PATH = Path("temp_lab_specs.json")
_PROMPTS_DIR = get_prompts_dir()


def load_context(profile_name: str) -> RuntimeContext:
    """Load API-backed runtime state for one profile."""

    try:
        return RuntimeContext.from_profile(
            profile_name,
            need_input=False,
            need_output=False,
            need_api=True,
            setup_logs=False,
        )
    except ConfigurationError as exc:
        logger.error(str(exc))
        sys.exit(1)


def cmd_sort(args):
    """Sort lab_specs.json alphabetically by lab name."""

    lab_specs_path = get_source_lab_specs_path()
    with open(lab_specs_path, encoding="utf-8") as f:
        data = json.load(f)

    sorted_data = dict(sorted(data.items()))

    # Write sorted data back
    with open(lab_specs_path, "w", encoding="utf-8") as f:
        json.dump(sorted_data, f, ensure_ascii=False, indent=2)
        f.write("\n")

    logger.info(f"✓ Sorted {len(data)} lab entries in {lab_specs_path}")


def cmd_fix_encoding(args):
    """Fix Unicode encoding by converting escape sequences to UTF-8."""

    lab_specs_path = get_source_lab_specs_path()

    # Bail out if file doesn't exist
    if not lab_specs_path.exists():
        raise FileNotFoundError(f"File not found: {lab_specs_path}")

    # Create backup if requested
    if args.backup:
        backup_path = lab_specs_path.with_suffix(".json.backup")
        shutil.copy2(lab_specs_path, backup_path)
        logger.info(f"✓ Created backup: {backup_path}")

    with open(lab_specs_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    with open(lab_specs_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")

    # Validate round-trip integrity
    with open(lab_specs_path, "r", encoding="utf-8") as f:
        validated_data = json.load(f)

    # Data mismatch after write
    if data != validated_data:
        raise ValueError("Data integrity check failed!")

    logger.info(f"✓ Fixed encoding in {lab_specs_path}")


def get_conversion_factor(lab_name, from_unit, to_unit, client, model_id, temperature=0.0):
    """Use LLM to get conversion factor from from_unit to to_unit."""

    system_prompt = (_PROMPTS_DIR / "conversion_factor_system.md").read_text(encoding="utf-8").strip()
    user_prompt = (
        (_PROMPTS_DIR / "conversion_factor_user.md")
        .read_text(encoding="utf-8")
        .strip()
        .format(
            lab_name=lab_name,
            from_unit=from_unit,
            to_unit=to_unit,
        )
    )

    completion = client.chat.completions.create(
        model=gateway_model(model_id),
        **({"reasoning_effort": "high"} if model_id == DEFAULT_MODEL_ID else {}),
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [{"type": "text", "text": user_prompt}],
            },
        ],
        temperature=temperature,
        max_tokens=16,
    )

    # Parse numeric response
    response = completion.choices[0].message.content.strip()

    try:
        return float(response)
    except (ValueError, TypeError):
        # Response is not a valid number (e.g., empty string or non-numeric text)
        return None


def get_optimal_range(lab_name, primary_unit, user_stats, client, model_id, temperature=0.0):
    """Use LLM to get an evidence-based optimal range for a lab test."""

    system_prompt = (_PROMPTS_DIR / "health_range_system.md").read_text(encoding="utf-8").strip()
    user_prompt = (
        (_PROMPTS_DIR / "health_range_user.md")
        .read_text(encoding="utf-8")
        .strip()
        .format(
            lab_name=lab_name,
            primary_unit=primary_unit,
            user_stats_json=json.dumps(user_stats),
        )
    )

    completion = client.chat.completions.create(
        model=gateway_model(model_id),
        **({"reasoning_effort": "high"} if model_id == DEFAULT_MODEL_ID else {}),
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [{"type": "text", "text": user_prompt}],
            },
        ],
        temperature=temperature,
        max_tokens=32,
    )

    return completion.choices[0].message.content.strip()


def parse_range_string(range_str, primary_unit=None):
    """Parse range string like '3.5-5.0' or '70-110' into min/max dict."""

    # Handle boolean units
    if primary_unit is not None and primary_unit.lower() in ["boolean"]:
        s = range_str.strip().lower()

        # Negative/absent boolean
        if s in ["negative", "absent", "none", "no", "false", "0", "0-0"]:
            return {"min": 0, "max": 0}

        # Positive/present boolean
        if s in ["positive", "present", "yes", "true", "1", "1-1"]:
            return {"min": 1, "max": 1}

    # Try range pattern (e.g., "3.5-5.0")
    match = re.match(r"^\s*([-\d\.]+)\s*[--]\s*([-\d\.]+)\s*$", range_str)

    # Matched a range pattern
    if match:
        try:
            return {"min": float(match.group(1)), "max": float(match.group(2))}
        except (TypeError, ValueError):
            return None

    # Try single value
    try:
        val = float(range_str.strip())
        return {"min": val, "max": val}
    except (AttributeError, TypeError, ValueError):
        return None


def cmd_build_conversions(args):
    """Build conversion factors from extracted CSV data."""

    context = load_context(args.profile)
    profile = context.profile
    client = context.openai_client
    if client is None:
        raise RuntimeError("API-backed lab-spec maintenance requires an OpenAI client.")

    input_csv = args.input or str(profile.output_path / "all.csv")
    output_json = args.output or str(TEMP_PATH)

    lab_units = defaultdict(set)

    # Collect unique lab/unit combinations from CSV
    with open(input_csv, newline="", encoding="utf-8") as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            lab_name = row.get("lab_name_enum") or row.get("lab_name")
            lab_unit = row.get("lab_unit_enum") or row.get("lab_unit")

            # Only track rows with both lab name and unit
            if lab_name and lab_unit:
                lab_units[lab_name].add(lab_unit)

    # Prepare conversion tasks
    labs_specs = {}
    conversion_tasks = []

    for lab_name, units in lab_units.items():
        units = list(units)
        primary_unit = units[0]
        alternatives = []
        for unit in units[1:]:
            conversion_tasks.append((lab_name, unit, primary_unit))
            alternatives.append({"unit": unit, "factor": None})
        labs_specs[lab_name] = {
            "primary_unit": primary_unit,
            "alternatives": alternatives,
        }

    # Execute conversion tasks in parallel
    def task_fn(args):
        lab_name, unit, primary_unit = args
        factor = get_conversion_factor(lab_name, unit, primary_unit, client, profile.extract_model_id)
        logger.info(f"  {lab_name}: {unit} → {primary_unit} = {factor}")
        return (lab_name, unit, primary_unit, factor)

    max_workers = args.workers or min(30, len(conversion_tasks))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(task_fn, args) for args in conversion_tasks]
        for future in concurrent.futures.as_completed(futures):
            lab_name, unit, primary_unit, factor = future.result()
            for alt in labs_specs[lab_name]["alternatives"]:
                # Match the alternative by unit name
                if alt["unit"] == unit:
                    alt["factor"] = factor
                    break

    # Save results
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(labs_specs, f, indent=2, ensure_ascii=False)

    logger.info(f"✓ Generated conversion factors for {len(labs_specs)} labs → {output_json}")


def cmd_build_ranges(args):
    """Build evidence-based optimal ranges using LLM."""

    context = load_context(args.profile)
    profile = context.profile
    client = context.openai_client
    if client is None:
        raise RuntimeError("API-backed lab-spec maintenance requires an OpenAI client.")

    # Load existing specs and user stats
    with open(LAB_SPECS_PATH, "r", encoding="utf-8") as f:
        labs_specs = json.load(f)

    user_stats_path = args.user_stats or "user_stats.json"
    with open(user_stats_path, "r", encoding="utf-8") as f:
        user_stats = json.load(f)

    # Prepare optimal range tasks
    optimal_range_tasks = [(lab_name, spec["primary_unit"]) for lab_name, spec in labs_specs.items()]

    def task_fn(args):
        lab_name, primary_unit = args
        optimal_range = get_optimal_range(lab_name, primary_unit, user_stats, client, profile.extract_model_id)
        parsed = parse_range_string(optimal_range, primary_unit)
        logger.info(f"  {lab_name}: {optimal_range}")
        return (lab_name, parsed)

    max_workers = args.workers or min(10, len(optimal_range_tasks))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(task_fn, args) for args in optimal_range_tasks]
        for future in concurrent.futures.as_completed(futures):
            lab_name, parsed_range = future.result()
            # Initialize ranges dict if missing
            if "ranges" not in labs_specs[lab_name]:
                labs_specs[lab_name]["ranges"] = {}

            labs_specs[lab_name]["ranges"]["default"] = parsed_range

    # Save results
    output_path = args.output or str(TEMP_PATH)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(labs_specs, f, indent=2, ensure_ascii=False)

    logger.info(f"✓ Generated optimal ranges for {len(optimal_range_tasks)} labs → {output_path}")


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    parser = argparse.ArgumentParser(
        description="Lab Specifications Manager - Manage lab_specs.json",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Commands:
    sort                    Sort lab_specs.json alphabetically
    fix-encoding            Fix Unicode encoding issues
    build-conversions       Build unit conversion factors from CSV data
    build-ranges            Build evidence-based optimal ranges using LLM

Examples:
    parselabs admin lab-specs sort
    parselabs admin lab-specs fix-encoding --backup
    parselabs admin lab-specs build-conversions --input output/all.csv
    parselabs admin lab-specs build-ranges --user-stats user_stats.json
""",
    )

    subparsers = parser.add_subparsers(dest="command", help="Command to execute")

    # sort command
    subparsers.add_parser("sort", help="Sort lab_specs.json alphabetically")

    # fix-encoding command
    fix_parser = subparsers.add_parser("fix-encoding", help="Fix Unicode encoding")
    fix_parser.add_argument(
        "--backup",
        action="store_true",
        default=True,
        help="Create backup before modifying (default: True)",
    )
    fix_parser.add_argument(
        "--no-backup",
        action="store_true",
        dest="backup",
        help="Don't create backup",
    )

    # build-conversions command
    conv_parser = subparsers.add_parser("build-conversions", help="Build conversion factors from CSV")
    conv_parser.add_argument("--profile", "-p", required=True, help="Profile to use for model/API settings")
    conv_parser.add_argument("--input", "-i", help="Input CSV file (default: output/all.csv)")
    conv_parser.add_argument(
        "--output",
        "-o",
        help="Output JSON file (default: temp_lab_specs.json)",
    )
    conv_parser.add_argument("--workers", "-w", type=int, help="Number of parallel workers")

    # build-ranges command
    range_parser = subparsers.add_parser("build-ranges", help="Build evidence-based optimal ranges using LLM")
    range_parser.add_argument("--profile", "-p", required=True, help="Profile to use for model/API settings")
    range_parser.add_argument("--user-stats", "-u", help="User stats JSON file")
    range_parser.add_argument("--output", "-o", help="Output JSON file")
    range_parser.add_argument("--workers", "-w", type=int, help="Number of parallel workers")

    args = parser.parse_args(argv)

    # No command given - show help
    if not args.command:
        parser.print_help()
        return 1

    # Execute command
    commands = {
        "sort": cmd_sort,
        "fix-encoding": cmd_fix_encoding,
        "build-conversions": cmd_build_conversions,
        "build-ranges": cmd_build_ranges,
    }

    commands[args.command](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
