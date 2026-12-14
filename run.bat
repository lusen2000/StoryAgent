set PY=E:\Anaconda\envs\showo2\python.exe
set SB_MODEL_DIR=E:\PyProj\t2i-story-agent\models\Z-Image-Turbo-bf16

set SB_REAL_CLIP=1
set SB_REAL_DINO=1
set SB_TH_CLIP=0.30
set SB_TH_DINO=0.55
set SB_TH_OVERALL=0.55

"%PY%" main.py --story chensheng --backend zimage --mode sequential --shots 4 --size 512x288 --style qin_rain
"%PY%" main.py --story chensheng --backend zimage --mode sequential --shots 4 --size 512x288 --style comic
echo.
pause
endlocal
