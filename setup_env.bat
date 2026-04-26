@echo off
echo Lutfen kullanmak istediginiz paket yoneticisini secin:
echo 1. Conda (Onerilen - CUDA araclarini otomatik kurar)
echo 2. Pip (Sistemde Python yuklu olmasini gerektirir)
set /p choice="Seciminiz (1 veya 2): "

if "%choice%"=="1" goto conda_install
if "%choice%"=="2" goto pip_install
goto end

:conda_install
echo Conda environment olusturuluyor...
call conda env create -f environment.yml
echo Kurulum tamamlandi. Cevreyi aktiflestirmek icin su komutu calistirin:
echo conda activate datathon_gpu_env
goto end

:pip_install
echo Sanal ortam (venv) olusturuluyor...
python -m venv .venv
echo Sanal ortam aktiflestiriliyor ve paketler kuruluyor...
call .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
echo Kurulum tamamlandi. Cevreyi aktiflestirmek icin su komutu calistirin:
echo .venv\Scripts\activate
goto end

:end
pause
