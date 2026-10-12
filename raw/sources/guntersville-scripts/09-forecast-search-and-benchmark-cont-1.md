    # Persistence first, and exactly once: it has no learner, so emitting it
    # inside the learner loop would put twelve identical baselines in the pool
    # and flatter every relative score measured against that pool.
    for label, arch in (("Persistence", F.Persistence()),
                        ("DampedPersistence",
                         F.DampedPersistence(climatology=ref_fn))):
        idx += 1
        prow = _row(_PERSISTENCE_CARD, arch, features)
        prow.update({"model_id": label, "learner": label, "family": label,
                     "hyperparam": "none", "structural_transparency": 1.0,
                     "feature_attribution": 1.0, "inputs": [], "n_features": 0,
                     "dependency_surface": 0, "engineered": ["_anchor"],
                     "complexity_class": 0,
                     "note": arch.description,
                     "tags": ["forecast", "anchored", "baseline"]})
        _score_into(prow, series, idx, arch, frame, features, windows,
                    ref_fn, args)
        series.setdefault(str(idx), {})["model_id"] = label
        candidates.append(prow)
        print(f"  {label + ' (baseline)':<40} select RMSE "
              f"{prow.get('rmse', float('nan')):6.3f}   holdout "
              f"{prow.get('holdout_rmse', float('nan')):6.3f}", flush=True)

    for card in chosen:
        archs = F.comparison_set(card.factory, max_lead=cfg.FORECAST_HORIZON_HOURS)
        for arch in archs:
            est = projected(card, arch)
            if est > args.budget:
                print(f"  skip {card.name}/{arch.name}: ~{est/60:.0f} min "
                      f"projected ({arch.n_models} fitted objects), "
                      f"budget {args.budget/60:.0f} min", flush=True)
                skipped.append(f"{card.name}/{arch.name}")
                continue
            idx += 1
            row = _row(card, arch, features)
            _score_into(row, series, idx, arch, frame, features, windows,
                        ref_fn, args)
            series.setdefault(str(idx), {})["model_id"] = row["model_id"]
            candidates.append(row)
            print(f"  {row['model_id']:<40} select RMSE "
                  f"{row.get('rmse', float('nan')):6.3f}   holdout "
                  f"{row.get('holdout_rmse', float('nan')):6.3f}", flush=True)


    bench = json.loads(BENCH.read_text(encoding="utf8"))
    bench["uses"]["forecast"] = {"candidates": candidates, "problems": {}}
    bench["forecast_windows"] = {
        "interim": True,
        "reason": ("GFS runs to 2023-05-31, so the bench's own select "
                   "(2023-07-01) and test (2024-02-01) windows hold no cycles; "
                   "and the gage is out 2022-07 to 2022-10, so these sit in the "
                   "later contiguous block"),
        "select_start": SELECT_START.strftime("%Y-%m-%d"),
        "test_start": TEST_START.strftime("%Y-%m-%d"),
        "train_window_hours": TRAIN_WINDOW_HOURS,
        "horizon_hours": cfg.FORECAST_HORIZON_HOURS,
        "skipped_pairs": skipped,
    }
    BENCH.write_text(json.dumps(bench, indent=1, ensure_ascii=False), encoding="utf8")

    SERIES.write_text(json.dumps({
        "generated": pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
        "horizon_hours": cfg.FORECAST_HORIZON_HOURS,
        "windows": bench["forecast_windows"],
        "series": series,
    }, separators=(",", ":")), encoding="utf8")

    print(f"\nwrote {len(candidates)} forecast candidates to {BENCH.name}")
    print(f"wrote {SERIES.name} ({SERIES.stat().st_size/1024:.0f} KB) "
          f"in {time.time()-t0:.0f}s")
    print("   rebuild the page with:  python dashboard/build.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

### run_fcsearch.ps1

Path: `C:/Users/nathan.barber/Documents/Projects/Guntersville Temperature Prediction/scripts/run_fcsearch.ps1`

```powershell
# Detached launcher for the forecast search (harness-backgrounded python dies).
$Project = "C:\Users\nathan.barber\Documents\Projects\Guntersville Temperature Prediction"
$Python  = "C:\Users\nathan.barber\AppData\Local\anaconda3\python.exe"
$LogDir  = Join-Path $Project "logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$p = Start-Process -FilePath $Python `
    -ArgumentList '-u','scripts\14_forecast_search.py','--origins','24','--refit-every','12','--lead-group','24' `
    -WorkingDirectory $Project `
    -RedirectStandardOutput (Join-Path $LogDir "fcsearch.log") `
    -RedirectStandardError  (Join-Path $LogDir "fcsearch.err") `
    -WindowStyle Hidden -PassThru
Set-Content -Path (Join-Path $LogDir "fcsearch.pid") -Value $p.Id -Encoding ascii
Write-Output ("forecast search PID: " + $p.Id)
```

### run_fcbench.ps1

Path: `C:/Users/nathan.barber/Documents/Projects/Guntersville Temperature Prediction/scripts/run_fcbench.ps1`

```powershell
$Project = "C:\Users\nathan.barber\Documents\Projects\Guntersville Temperature Prediction"
$Python  = "C:\Users\nathan.barber\AppData\Local\anaconda3\python.exe"
$LogDir  = Join-Path $Project "logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$p = Start-Process -FilePath $Python `
    -ArgumentList '-u','scripts\15_export_forecast_bench.py','--origins','60','--traces','6' `
    -WorkingDirectory $Project `
    -RedirectStandardOutput (Join-Path $LogDir "fcbench.log") `
    -RedirectStandardError  (Join-Path $LogDir "fcbench.err") `
    -WindowStyle Hidden -PassThru
Set-Content -Path (Join-Path $LogDir "fcbench.pid") -Value $p.Id -Encoding ascii
Write-Output ("forecast bench PID: " + $p.Id)
```
