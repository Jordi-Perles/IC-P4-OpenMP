#include "sample.h"
#include "knn.h"
#include "mnist.h"
#include "crossValidation.h"

#include "timer.h"

#include <cassert>
#include <cmath>
#include <string>
#include <iostream>
#include <vector>
#include <iostream>
#include <cassert>
#include <algorithm>
#include <cstdlib>

#include <omp.h>

using namespace knn;
using namespace mnist;
using namespace crossValidation;

/// <summary>
/// Finds the best K parameter of the KNN by performing an N-Fold Cross Validation for the specified range of K.
/// </summary>
/// <param name="minK">The minimum K parameter to be tested.</param>
/// <param name="maxK">The maximum K parameter to be tested.</param>
/// <param name="dataset">The dataset to be used during the cross validation.</param>
/// <param name="folds">The number of folds.</param>
/// <returns>
/// The value of K that better performs in the cross validation.
/// </returns>
int fineTuning(unsigned int minK, unsigned int maxK, const std::vector<TSample> &dataset, unsigned int folds)
{
    assert(minK >= 1 && maxK > minK);

    CrossValidation crossValidation = CrossValidation::NFold(dataset, folds);
    std::cout<<"Starting search for best K parameter in range ["<<minK<<", "<<maxK<<"] using "<<crossValidation.getName()<<" with "<<dataset.size()<<" samples."<<std::endl;

    const unsigned int nK = maxK - minK + 1;
    std::vector<std::vector<TSample>> trainF(folds), valF(folds); // particiones de cada fold
    std::vector<double> res(nK * folds);                          // una casilla por tarea (K, fold)
    std::vector<char> token(folds);                               // solo sirve para expresar las dependencias
    char *dep = token.data();

    #pragma omp parallel
    #pragma omp single
    {
        for(unsigned int f = 0; f < folds; f++)
        {
            // Tarea productora: prepara la particion del fold f
            #pragma omp task firstprivate(f) shared(trainF, valF, crossValidation) depend(out: dep[f])
            crossValidation.splitDataset(trainF[f], valF[f], f);

            // Tareas consumidoras: una por cada K, esperan solo a su fold
            for(unsigned int ik = 0; ik < nK; ik++)
            {
                #pragma omp task firstprivate(f, ik) shared(trainF, valF, res, crossValidation) depend(in: dep[f])
                res[ik * folds + f] = crossValidation.validateFold(minK + ik, trainF[f], valF[f]);
            }
        }
        #pragma omp taskwait
    }

    // Reduccion secuencial, en el mismo orden que la version original
    unsigned int bestK = minK;
    double bestAccuracy = 0.0;
    for(unsigned int ik = 0; ik < nK; ik++)
    {
        double accuracy = 0.0;
        for(unsigned int f = 0; f < folds; f++)
            accuracy += res[ik * folds + f];
        accuracy /= folds;
        std::cout<<"K: "<<minK + ik<<" Accuracy: "<<accuracy * 100<<"%"<<std::endl;
        if(accuracy > bestAccuracy)
        {
            bestAccuracy = accuracy;
            bestK = minK + ik;
        }
    }

    return bestK;
}

/// <summary>
/// Evaluates the classifier on the test set distributing the samples among OpenMP tasks.
/// tasksPerThread: numero de tareas que se crean por cada hilo (granularidad).
/// </summary>
double evaluateTest(const KNN &knn, const std::vector<TSample> &test, std::vector<int> &labels, int tasksPerThread)
{
    const int n = test.size();
    labels.assign(n, 0);   // cada iteracion escribe en su propia posicion: sin carrera
    int matches = 0;

    #pragma omp parallel
    #pragma omp single
    {
        // Se usa num_tasks y no grainsize: libgomp ejecuta un taskloop de forma
        // secuencial (sin diferir tareas) si crea mas de 64 tareas por hilo,
        // y con grainsize fijo eso ocurria con pocos hilos.
        const int numTasks = tasksPerThread * omp_get_num_threads();

        // Cada tarea clasifica un bloque de muestras; los aciertos se suman con reduction
        #pragma omp taskloop num_tasks(numTasks) reduction(+:matches) shared(knn, test, labels)
        for(int i = 0; i < n; i++)
        {
            labels[i] = knn.classify(test[i]);
            if(labels[i] == test[i].label) matches++;
        }
    }   // al salir del taskloop todas sus tareas han terminado

    return matches / (double)n;
}

/// <summary>
/// Loads the MNIST dataset.
/// </summary>
/// <param name="train">The output training data.</param>
/// <param name="test">The output test data.</param>
/// <returns>
/// True if the dataset was loaded successfully, false otherwise.
/// </returns>
bool loadDataset(std::vector<TSample> &train, std::vector<TSample> &test)
{
    // Load training data.
    std::string img_path = "train/train-images-idx3-ubyte";
    std::string label_path = "train/train-labels-idx1-ubyte";
    if(!loadMnist(img_path.c_str(), label_path.c_str(), train))
    {
        std::cout<<"The training data could not be read"<<std::endl;
        
        return false;
    }
    
    // Load testing data.
    img_path = "test/t10k-images-idx3-ubyte";
    label_path = "test/t10k-labels-idx1-ubyte";
    if(!loadMnist(img_path.c_str(), label_path.c_str(), test))
    {
        std::cout<<"The test data could not be read"<<std::endl;
        
        return false;
    }
    
    return true;
}

/// <summary>
/// The entry point.
/// </summary>
/// <param name="argc">The number of arguments.</param>
/// <param name="argv">The arguments.</param>
int main(int argc, char** argv) 
{
    // Uso: ./cv [muestras_entrenamiento=20000 o $KNN_TRAIN_SIZE] [tareas_por_hilo=4]
    const char *envSize = std::getenv("KNN_TRAIN_SIZE");   // misma variable que el script MPI de la P3
    std::size_t trainSize = argc > 1 ? std::atoi(argv[1]) : (envSize ? std::atoi(envSize) : 20000);
    int tasksPerThread = argc > 2 ? std::atoi(argv[2]) : 4;

    // Load MNIST dataset.
    double totalStart = omp_get_wtime();
    std::vector<TSample> train;
    std::vector<TSample> test;
    if(!loadDataset(train, test))
    {
        return 1;
    }

    // Igual que en la P3: KNN_TRAIN_SIZE recorta el entrenamiento, que se usa
    // tanto en el ajuste de K como en la evaluacion final.
    if(trainSize < train.size()) train.erase(train.begin() + trainSize, train.end());
    std::cout<<"Training samples: "<<train.size()<<std::endl;
    
    // Fine tune the KNN classifier with training data.
    double start = omp_get_wtime();
    int k = fineTuning(1, 10, train, 5);
    std::cout<<"Best k: "<<k<<" found in "<<omp_get_wtime() - start<<" seconds"<<std::endl;
    
    // Test the classifier with testing data.
    start = omp_get_wtime();
    std::vector<int> labels;
    KNN knn(train, k);
    double accuracy = evaluateTest(knn, test, labels, tasksPerThread);
    
    std::cout<<"Test accuracy: "<<accuracy<<" completed in "<<omp_get_wtime() - start<<" seconds"<<std::endl;
    
    std::cout<<"Total elapsed time "<<omp_get_wtime() - totalStart<<" seconds"<<std::endl;
    
    return 0;
}
