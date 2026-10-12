            # Rebuild the hyperparameters from the string the bench recorded, so
            # the refit here is the same estimator that was scored there.
            kwargs = {}
            if c["hyperparam"] != "defaults":
                for item in c["hyperparam"].split(","):
                    name, _, value = item.strip().partition("=")
                    # Integer-valued hyperparameters must stay integers. Parsing
                    # everything as float turns RandomForest's d=12 into 12.0,
                    # which sklearn rejects outright: "max_depth must be an int
                    # ... Got 12.0 instead." The bench writes ints without a
                    # decimal point, so the literal carries its own type.
                    value = value.strip()
                    kwargs[name] = float(value) if "." in value or "e" in value.lower()                         else int(value)

            model = card.factory(**kwargs).fit(f["train"][cols],
                                               f["train"][cfg.TARGET])

            entry = {
                "frame": fkey,
                "model_id": c["model_id"],
                "family": c["family"],
                "feature_set": c["feature_set"],
                "hyperparam": c["hyperparam"],
                "n_features": len(cols),
            }
            for part in ("select", "holdout"):
                k = args.step
                pred = np.asarray(model.predict(f[part][cols]), dtype="float64")
                # Bootstrap the FULL-rate residual, not the stored one. The
                # subsampling is a display decision; the interval has to describe
                # the metric the bench actually reports.
                obs_full = np.asarray(f[part][cfg.TARGET], dtype="float64")
                entry[part + "_ci"] = block_bootstrap(pred - obs_full,
                                                      draws=args.draws)
                entry[part] = np.round(pred, args.round).tolist()[::k]
                if hasattr(model, "predict_sd"):
                    # include_noise=False deliberately. The True branch adds
                    # `self.var`, the GP's REGULARISATION parameter, as if it
                    # were the observation noise variance -- at v=10 that is
                    # about 700x the actual residual variance and yields a
                    # predictive sd near 20 degC on a 0.74 degC RMSE, covering
                    # 100% of observations. The latent band is what scoring.py
                    # feeds to CRPS, so plotting it keeps the picture and the
                    # score describing the same quantity.
                    sd = np.asarray(
                        model.predict_sd(f[part][cols], include_noise=False),
                        dtype="float64")
                    entry[part + "_sd"] = np.round(sd, args.round).tolist()[::k]
                    # Measured coverage, so the band is never read as nominal.
                    # Only over hours with an observation: obs_full is NaN where
                    # the gage was down, and `NaN <= x` is False, which would
                    # silently count every outage hour as a miss.
                    seen = np.isfinite(obs_full)
                    if seen.any():
                        inside = (np.abs(pred[seen] - obs_full[seen])
                                  <= 1.959963985 * sd[seen])
                        entry[part + "_cover95"] = round(float(np.mean(inside)), 4)
            payload["series"][use][str(i)] = entry
            print(f"    [{i}] {c['model_id']}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf8")
    n = sum(len(v) for v in payload["series"].values())
    print(f"\nwrote {OUT}  ({OUT.stat().st_size / 1024:.0f} KB, {n} traces, "
          f"{len(payload['frames'])} frames) in {time.time() - t0:.0f}s")
    print("   rebuild the page with:  python dashboard/build.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

### run_export.ps1

Path: `C:/Users/nathan.barber/Documents/Projects/Guntersville Temperature Prediction/scripts/run_export.ps1`

```powershell
# Launch the candidate export as a detached process.
#
# Run through the Bash tool's background mechanism it died three times in a row
# after printing only its first header -- no traceback, no Windows error event,
# 16 GB of RAM free. A detached process with its own console survives, which is
# the same reason the GFS supervisor is launched this way.
$Project = "C:\Users\nathan.barber\Documents\Projects\Guntersville Temperature Prediction"
$Python  = "C:\Users\nathan.barber\AppData\Local\anaconda3\python.exe"
$LogDir  = Join-Path $Project "logs"

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

$p = Start-Process -FilePath $Python `
    -ArgumentList '-u', 'scripts\11_export_dashboard_data.py' `
    -WorkingDirectory $Project `
    -RedirectStandardOutput (Join-Path $LogDir "export_threeway.log") `
    -RedirectStandardError  (Join-Path $LogDir "export_threeway.err") `
    -WindowStyle Hidden -PassThru

Set-Content -Path (Join-Path $LogDir "export.pid") -Value $p.Id -Encoding utf8
Write-Output ("export PID: " + $p.Id)
```

### run_series.ps1

Path: `C:/Users/nathan.barber/Documents/Projects/Guntersville Temperature Prediction/scripts/run_series.ps1`

```powershell
# Detached launcher for the series export. Harness-backgrounded python runs of
# these long scripts have died silently after their first header; a detached
# process with its own console does not.
$Project = "C:\Users\nathan.barber\Documents\Projects\Guntersville Temperature Prediction"
$Python  = "C:\Users\nathan.barber\AppData\Local\anaconda3\python.exe"
$LogDir  = Join-Path $Project "logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

$p = Start-Process -FilePath $Python `
    -ArgumentList '-u', 'scripts\13_export_series.py' `
    -WorkingDirectory $Project `
    -RedirectStandardOutput (Join-Path $LogDir "series_export.log") `
    -RedirectStandardError  (Join-Path $LogDir "series_export.err") `
    -WindowStyle Hidden -PassThru

Set-Content -Path (Join-Path $LogDir "series.pid") -Value $p.Id -Encoding ascii
Write-Output ("series export PID: " + $p.Id)
```

