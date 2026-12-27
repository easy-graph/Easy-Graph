@echo off
setlocal
pushd "%~dp0.." || exit /b 1
mkdir build || (
    echo Cannot create build. Move any previous build directory outside the checkout and retry. >&2
    popd
    exit /b 1
)
python -m build --wheel --no-isolation
set "result=%errorlevel%"
popd
exit /b %result%
