"""Refresh real file sizes/config metadata; no model weights are downloaded."""

from advisor.catalog import refresh_catalog


def main():
    catalog = refresh_catalog()
    print(f"Cached {len(catalog['options'])} real quantization options.")
    for error in catalog["errors"]:
        print(error)
    if not catalog["options"]:
        raise SystemExit("No metadata available. Check network and curated repository IDs.")


if __name__ == "__main__":
    main()
