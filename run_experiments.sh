#!/usr/bin/env bash
# Lanza los experimentos de la Tarea 3 y guarda los tiempos en resultados.csv
# Uso (desde la carpeta build):  ../run_experiments.sh
# Se pueden cambiar los parametros con variables de entorno, p. ej.:
#   SIZES="10000" THREADS="1 2 4 8" REPS=5 ../run_experiments.sh
set -euo pipefail

SIZES=${SIZES:-"10000"}                  # muestras de entrenamiento (KNN_TRAIN_SIZE de la P3)
THREADS=${THREADS:-"1 3 6 9 12 15 18 21 24"}  # mismos valores que los procesos MPI de la P3
TPT=${TPT:-"4"}                         # tareas por hilo en el taskloop del test (num_tasks = TPT*hilos)
REPS=${REPS:-3}                          # repeticiones por configuracion
OUT=${OUT:-resultados.csv}

export OMP_PROC_BIND=${OMP_PROC_BIND:-close}   # afinidad constante entre experimentos
export OMP_PLACES=${OMP_PLACES:-cores}

echo "version,muestras,hilos,tareas_por_hilo,rep,bestK,t_ajuste,acc_test,t_test,t_total" > "$OUT"

parse() {   # extrae los datos de la salida del programa
    awk '/^Best k:/ {k=$3; ta=$6} /^Test accuracy:/ {acc=$3; tt=$6} /^Total elapsed time/ {tot=$4}
         END {print k "," ta "," acc "," tt "," tot}'
}

for n in $SIZES; do
  for r in $(seq 1 "$REPS"); do
    echo "secuencial n=$n rep=$r"
    echo "seq,$n,1,-,$r,$(./cv_seq "$n" | parse)" >> "$OUT"
  done
  for p in $THREADS; do
    for g in $TPT; do
      for r in $(seq 1 "$REPS"); do
        echo "tareas n=$n hilos=$p tareas_por_hilo=$g rep=$r"
        echo "tasks,$n,$p,$g,$r,$(OMP_NUM_THREADS=$p ./cv "$n" "$g" | parse)" >> "$OUT"
      done
    done
  done
done
echo "Hecho: $OUT"
