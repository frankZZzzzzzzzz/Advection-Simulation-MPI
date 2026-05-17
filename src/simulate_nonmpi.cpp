#include <cassert>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

#include "field_nonmpi.hpp"

// Just to make sure, using namespace std is not recommended 
// but this makes the code easier to follow for this example!
using namespace std;
using namespace buildProject;

int main(int argc, char *argv[]) {
    // Argument parsing
    unsigned int N = atoi(argv[1]);
    unsigned int NT = atoi(argv[2]);
    double domain_length = atof(argv[3]);
    double T = atof(argv[4]);
    double u = atof(argv[5]);
    double v = atof(argv[6]);
    unsigned int num_plots = argc > 7 ? max(atoi(argv[7]), 1) : 4;
    int num_threads = argc > 8 ? max(atoi(argv[8]), 1) : 1;

    double dt = T / static_cast<double>(NT);
    double dx = domain_length / static_cast<double>(N);
    double dx_denom = sqrt(2.0 * (pow(u, 2) + pow(v, 2)));

    cout << "=== Inputs ===\n";
    cout << "Matrix dimension:\t\t" << N;
    cout << "\nNumber of timesteps:\t\t" << NT;
    cout << "\nDomain length:\t\t\t" << domain_length;
    cout << "\nTotal physical timespan:\t" << T;
    cout << "\nX velocity scalar:\t\t" << u;
    cout << "\nY velocity scalar:\t\t" << v;
    cout << "\n=== Info ===";
    cout << "\ndt\t\t\t\t" << dt;
    cout << "\ndx\t\t\t\t" << dx << endl;

    assert((dt <= (dx / dx_denom)) && "Courant stability condition");

    cout << "Estimated memory:\t\t" << 2 * (N + 2) * (N + 2) * sizeof(double)
         << endl;

    Field f(N, domain_length, num_threads);

    filesystem::create_directory("data");

    ofstream output;
    /* Initial data output */
    output.open("data/data_0.csv");
    output << f << endl;
    output.close();
    unsigned int prev_limit = 0;
    double total_duration = 0;
    for (unsigned int i = 1; i <= num_plots; i++) {
        unsigned int t_limit = (NT * i) / num_plots;
        unsigned int this_iter = t_limit - prev_limit;
        double start = omp_get_wtime();
        f.step(u, v, dt, this_iter, num_threads);
        double end = omp_get_wtime();
        total_duration += end - start;
        prev_limit = t_limit;
        cout << "Finished time iteration: " << t_limit << "\n";
        string filename = "data/data_" + to_string(t_limit) + ".csv";
        output.open(filename);
        output << f << endl;
        output.close();
    }

    cout << "Grind rate: " << static_cast<double>(NT) / total_duration
         << " iterations/s, Thread Count:" << num_threads;
    cout << " Runtime: " << total_duration << "\n";

    return 0;
}
