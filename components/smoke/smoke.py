import argparse
import os


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_data", required=True)
    args = parser.parse_args()

    print(f"PATH: {args.raw_data}")
    print(f"EXISTS: {os.path.exists(args.raw_data)}")
    if os.path.isdir(args.raw_data):
        entries = os.listdir(args.raw_data)
        print(f"COUNT: {len(entries)}")
        print(f"ENTRIES: {entries[:20]}")


if __name__ == "__main__":
    main()
