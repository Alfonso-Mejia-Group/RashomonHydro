    parked = {k: n for k, n in counts.items() if n >= args.threshold}
    by_group: dict[str, int] = defaultdict(int)
    for k in parked:
        by_group[k.split("|")[1]] += 1

    print("scanned %d log files" % len(logs))
    print("  keys with at least one failure : %d" % len(counts))
    print("  keys at or over the threshold  : %d  (%s)"
          % (len(parked), ", ".join("%s %d" % (g, n) for g, n in sorted(by_group.items()))))
    hist: dict[int, int] = defaultdict(int)
    for n in counts.values():
        hist[n] += 1
    print("  failures per key: "
          + ", ".join("%dx:%d" % (n, c) for n, c in sorted(hist.items())))
    if parked:
        sample = sorted(parked)[:4]
        print("  e.g. " + ", ".join(sample))
    print("  requests avoided per pass, once parked: ~%d" % (len(parked) * 128))

    if args.dry_run:
        print("\n--dry-run: nothing written")
        return 0

    path = Path(args.ledger)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = path.read_text(encoding="utf8") if path.exists() else ""
    with path.open("a", encoding="utf8") as fh:
        for key, n in sorted(counts.items()):
            fh.write(json.dumps({"k": key, "r": "absent", "c": n,
                                 "t": last.get(key, "1970-01-01T00:00:00Z")},
                                separators=(",", ":")) + "\n")
    print("\nwrote %d records to %s%s"
          % (len(counts), path, " (appended)" if existing else ""))
    print("the next pass will skip the %d parked keys" % len(parked))
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

