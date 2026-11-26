@echo off
REM ============================================================
REM  Compila o relatorio SEM precisar de Perl/latexmk.
REM  Basta dar DUPLO-CLIQUE neste arquivo.
REM
REM  A fonte continua sendo main.tex, mas a saida sai com o nome
REM  definido em JOB abaixo (-jobname). Assim o PDF ja nasce com
REM  o nome de entrega e nao e preciso renomear nada a mao --
REM  renomear o PDF depois faria a copia renomeada ficar velha na
REM  compilacao seguinte.
REM ============================================================
cd /d "%~dp0"

set "JOB=Rapport_PRE2026_Zancheta_Vinicius"

set "PDFLATEX=C:\Users\vinic\AppData\Local\Programs\MiKTeX\miktex\bin\x64\pdflatex.exe"
set "BIBTEX=C:\Users\vinic\AppData\Local\Programs\MiKTeX\miktex\bin\x64\bibtex.exe"

echo [1/4] pdflatex...
"%PDFLATEX%" -interaction=nonstopmode -synctex=1 -jobname="%JOB%" main.tex
echo [2/4] bibtex...
"%BIBTEX%" "%JOB%"
echo [3/4] pdflatex...
"%PDFLATEX%" -interaction=nonstopmode -jobname="%JOB%" main.tex
echo [4/4] pdflatex...
"%PDFLATEX%" -interaction=nonstopmode -jobname="%JOB%" main.tex

REM NAO apagar .aux .toc .lof .out .bbl : sao o cache que o LaTeX usa para
REM resolver as referencias cruzadas. Se forem apagados, qualquer compilacao
REM de uma passagem so depois disso gera "??" no lugar de todos os numeros de
REM secao, equacao e figura, e o sumario some. Apagar so o que e descartavel:
echo Limpando arquivos temporarios...
del /q "%JOB%.log" "%JOB%.blg" "%JOB%.synctex.gz" "%JOB%.fls" "%JOB%.fdb_latexmk" 2>nul

echo.
echo ============================================================
echo  PRONTO! Abra %JOB%.pdf nesta pasta.
echo ============================================================
pause
