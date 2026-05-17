#include <mpi.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

#include "field_mpi.hpp"

using namespace std;
using namespace buildProject;

void my_mpi_assert(bool cond, string const& msg) {
    if (!cond) {
        cout << msg << endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

// Note that below is not necessary (MPI_Init should take care of this)
// But here I demonstrate how we can use MPI_BCast
void my_argument_init(int argc, char* argv[], MPI_Comm& comm, int const& rank,
                      unsigned int& N, unsigned int& NT, double& domain_length,
                      double& T, double& u, double& v, unsigned int& num_plots,
                      int& num_threads) {
    if (rank == 0) {
        N = atoi(argv[1]);
        NT = atoi(argv[2]);
        domain_length = atof(argv[3]);
        T = atof(argv[4]);
        u = atof(argv[5]);
        v = atof(argv[6]);
        num_plots = argc > 7 ? max(atoi(argv[7]), 0) : 4;
        num_threads = argc > 8 ? max(atoi(argv[8]), 1) : 1;

        unsigned int ints[3] = {N, NT, num_plots};
        double ds[4] = {domain_length, T, u, v};
        MPI_Bcast(ints, 3, MPI_UNSIGNED, 0, comm);
        MPI_Bcast(ds, 4, MPI_DOUBLE, 0, comm);
        MPI_Bcast(&num_threads, 1, MPI_INT, 0, comm);

        cout << "=== Inputs ===\n";
        cout << "Matrix dimension:\t\t" << N;
        cout << "\nNumber of timesteps:\t\t" << NT;
        cout << "\nDomain length:\t\t\t" << domain_length;
        cout << "\nTotal physical timespan:\t" << T;
        cout << "\nX velocity scalar:\t\t" << u;
        cout << "\nY velocity scalar:\t\t" << v << "\n";
    } else {
        unsigned int ints[4];
        double ds[4];
        MPI_Bcast(ints, 4, MPI_UNSIGNED, 0, comm);
        MPI_Bcast(ds, 4, MPI_DOUBLE, 0, comm);
        MPI_Bcast(&num_threads, 1, MPI_INT, 0, comm);

        N = ints[0];
        NT = ints[1];
        domain_length = ds[0];
        T = ds[1];
        u = ds[2];
        v = ds[3];
        num_plots = ints[2];
    }
}

double run_step(Field& f, double u, double v, double dt, unsigned int iter_num, int num_threads) {
    double starttime, endtime;
    starttime = omp_get_wtime();
    f.step(u, v, dt, iter_num, num_threads);
    endtime = omp_get_wtime();
    return endtime - starttime;
}

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);

    /* MPI Setup */
    MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_ARE_FATAL);  // Default behavior

    int num_rank;
    MPI_Comm_size(MPI_COMM_WORLD, &num_rank);
    my_mpi_assert((num_rank >= 0), "Number of MPI processes must be greater than zero.");

    int proc_side = static_cast<int>(floor(sqrt(static_cast<double>(num_rank)))); // (int)(sqrt((double)num_rank))
    my_mpi_assert((proc_side * proc_side == num_rank), "Number of MPI processes must be a square number.");

    int dims[2] = {proc_side, proc_side};
    MPI_Dims_create(num_rank, 2, dims);

    int periods[2] = {true, true};
    int reorder = true;
    MPI_Comm new_communicator;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, reorder, &new_communicator);

    int rank;
    int coords[2];
    MPI_Comm_size(new_communicator, &num_rank);
    proc_side = static_cast<int>(floor(sqrt(static_cast<double>(num_rank))));
    my_mpi_assert((proc_side * proc_side == num_rank), "Number of MPI processes must be a square number.");

    MPI_Comm_rank(new_communicator, &rank);
    MPI_Cart_coords(new_communicator, rank, 2, coords);
    my_mpi_assert((rank != 0) || (coords[0] == 0 && coords[1] == 0), "Coordinate 0,0 must be rank 0.");

    /* Parameter Parsing */
    unsigned int N, NT;
    double domain_length, T, u, v;
    unsigned int num_plots;
    int num_threads;
    my_argument_init(argc, argv, new_communicator, rank, N, NT, domain_length, T, u, v, num_plots, num_threads);
    my_mpi_assert((N % proc_side == 0), "Matrix dimension must be divisible by a n, where n^2 is the number of ranks.");

    double dt = T / static_cast<double>(NT);
    double dx = domain_length / static_cast<double>(N);

    // Stability condition
    double dx_denom = sqrt(2.0 * (pow(u, 2) + pow(v, 2)));
    my_mpi_assert((dt <= (dx / dx_denom)), "Courant stability condition");

    if (rank == 0) {
        cout << "=== Info ===";
        cout << "\ndt\t\t\t\t" << dt;
        cout << "\ndx\t\t\t\t" << dx << "\n";
        cout << "Estimated memory:\t\t"
             << 2 * (N + 2) * (N + 2) * sizeof(double) << endl;
    }

    /* Make field */
    Field f(N, domain_length, num_threads, new_communicator, proc_side,
            coords[0], coords[1]);

    filesystem::create_directory("data");

    double total_duration = 0;
    if (num_plots == 0)
        total_duration = run_step(f, u, v, dt, NT, num_threads);
    else {
        f.distributed_write("data/data_0.csv");

        unsigned int prev_limit = 0;
        for (unsigned int i = 1; i <= num_plots; i++) {
            unsigned int t_limit = (NT * i) / num_plots;
            unsigned int this_iter = t_limit - prev_limit;
            total_duration +=
                run_step(f, u, v, dt, this_iter, num_threads);
            prev_limit = t_limit;
            MPI_Barrier(new_communicator);
            if (rank == 0)
                cout << "Finished time iteration: " << t_limit << "\n";
            f.distributed_write("data/data_" + to_string(t_limit) + ".csv");
        }
    }
    
    if (rank == 0)
        cout << "Finished everything." << endl;

    MPI_Barrier(new_communicator);
    double global_max_duration;
    MPI_Reduce(&total_duration, &global_max_duration, 1, MPI_DOUBLE, MPI_MAX, 0, new_communicator);
    if (rank == 0) {
        cout << "Grind rate: " << static_cast<double>(NT) / global_max_duration
            << " iterations/s"
            << ", Number of Ranks: " << num_rank
            << ", Thread Count: " << num_threads
            << ", Runtime: " << global_max_duration << "\n";
    }
    
    MPI_Finalize();

    //return 0;
}
