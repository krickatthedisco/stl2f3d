# Usage from the project root with the environment activated
#   .\limited.ps1 -m stl2f3d --help
#   .\limited.ps1 tests/unit.py
# Limit only the current process and its children for the duration of the command.
$process = Get-Process -Id $PID
$original = $process.ProcessorAffinity
$settings = @{}
foreach ($key in 'STL2F3D_OPENCL','STL2F3D_WORKERS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS') {
    $settings[$key] = [Environment]::GetEnvironmentVariable($key, 'Process')
}
try {
    $mask = $original.ToInt64()
    $available = 0..62 | Where-Object { ($mask -band ([long]1 -shl $_)) -ne 0 }
    $count = [Math]::Max(1, [int][Math]::Floor(@($available).Count * 0.5))
    $limited = [long]0
    # The last ones: on processors with two kinds of cores these are the efficient, cooler ones
    $available | Select-Object -Last $count | ForEach-Object { $limited = $limited -bor ([long]1 -shl $_) }
    $process.ProcessorAffinity = [intptr]$limited
    $env:STL2F3D_OPENCL = '1'
    $env:STL2F3D_WORKERS = [string][Math]::Min(4, $count)
    $env:OPENBLAS_NUM_THREADS = '1'
    $env:OMP_NUM_THREADS = '1'
    & python @args
    $result = $LASTEXITCODE
} finally {
    $process.ProcessorAffinity = $original
    foreach ($key in $settings.Keys) {
        [Environment]::SetEnvironmentVariable($key, $settings[$key], 'Process')
    }
}
exit $result
