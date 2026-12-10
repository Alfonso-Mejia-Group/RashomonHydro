# Where the project's DATA lives, which is no longer where its CODE lives.
#
# The PowerShell half of rashomon.paths. The GFS pipeline writes two things
# outside the repository -- the weather store under data\weather, and its own
# pass logs under logs\ -- and both followed "the folder above scripts\" until
# the code and the record were split into separate folders.
#
# Dot-source it:
#
#     . (Join-Path $PSScriptRoot "_data_root.ps1")
#     $DataRoot = Get-DataRoot -RepoRoot $Project
#
# Read here and nowhere else, for the same reason the Python side does: the
# failure worth guarding against is a PARTIAL move. Three independent reads
# of the same variable is two chances for one to be forgotten, and a pipeline
# that writes its store to one root and its logs to another is harder to
# diagnose than one that cannot find anything at all.

function Get-DataRoot {
    <#
    .SYNOPSIS
        The folder holding the project's data, defaulting to the repo root.
    .DESCRIPTION
        Honours RASHOMON_DATA_ROOT. Unset -- or set to blank, which is what
        `set RASHOMON_DATA_ROOT=` leaves behind -- it returns $RepoRoot, so a
        checkout that keeps code and data together needs no configuration.
        Blank is treated as unset deliberately: resolving an empty string
        would silently point every path at the current working directory, a
        wrong answer that still looks like a path.
    #>
    param(
        [Parameter(Mandatory = $true)]
        [string] $RepoRoot
    )

    $configured = $env:RASHOMON_DATA_ROOT
    if ([string]::IsNullOrWhiteSpace($configured)) {
        return $RepoRoot
    }
    return [System.IO.Path]::GetFullPath($configured.Trim())
}
