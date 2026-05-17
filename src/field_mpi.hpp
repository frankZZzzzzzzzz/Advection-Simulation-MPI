#ifndef BUILDPROJ_FIELD_MPI_H_
#define BUILDPROJ_FIELD_MPI_H_
#include <mpi.h>
#include <omp.h>

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <ios>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

int const DOUBLES_PER_CACHE_LINE = 8;
unsigned int const DEFAULT_BOUNDARY_SIZE = 2;  // Number of ghost cells/range of boundary

namespace buildProject {
inline double lax_method(double in, double ip, double jn, double jp, double u,
                         double v, double rc_multiple) {
    double lc = (in + ip + jn + jp) / 4.0;
    double rc = (u * (ip - in)) + (v * (jp - jn));
    rc *= rc_multiple;
    return lc + rc;
}

class Field {
   public:
    /* Calculation Variables */
    unsigned int const N_global;         // Must be declared first
    unsigned int const BR = DEFAULT_BOUNDARY_SIZE;  // Size of boundary
    double const domain_length_global;
    double const dx;

    /* MPI Variables */
    MPI_Comm comm;
    int const proc_side;  // Number of ranks per side; we will treat it as a Cartesian grid of ranks of proc_side * proc_side
    int const mpii;
    int const mpij;
    std::vector<std::vector<int>> other_ranks;

    unsigned int const N;  // Must be declared first
    double const domain_length;
    int const starti;
    int const endi;
    int const startj;
    int const endj;

    /**
     * @brief Construct a new Field object.
     * 
     * @param _N Length of each side of the mesh, globally
     * @param _domain_length Physical Cartesian domain length
     * @param num_threads Number of threads to use for initializing the initial Gaussian pulse, per rank
     * @param _comm The communicator to use for this Field
     * @param _proc_side Number of ranks per side; we will treat it as a Cartesian grid of ranks of proc_side * proc_side
     * @param _mpii The i index in the MPI Cartesian grid
     * @param _mpij The j index in the MPI Cartesian grid
     */
    Field(unsigned int _N, double _domain_length, int num_threads = 1,
          MPI_Comm _comm = MPI_COMM_WORLD, int _proc_side = 1, int _mpii = 0,
          int _mpij = 0)
        : N_global(_N),
          domain_length_global(_domain_length),
          dx(_domain_length / static_cast<double>(_N)),
          comm(_comm),
          proc_side(_proc_side),
          mpii(_mpii),
          mpij(_mpij),
          other_ranks(_proc_side, std::vector<int>(_proc_side, 0)),
          N(_N / _proc_side),
          domain_length(_domain_length / _proc_side),
          starti(N * _mpii),
          endi(N * (_mpii + 1)),
          startj(N * _mpij),
          endj(N * (_mpij + 1)),
          c_curr(N + (2 * BR)),
          c_next(N + (2 * BR), std::vector<double>(N + (2 * BR), 0.0)),
          buffer_east(N * BR, 0.0),  // Note that we allocate a separate buffer for east and west
          buffer_west(N * BR, 0.0) {
        if (N <= 0) throw std::invalid_argument("N must be greater than zero.");
        int coords[2];
        for (int row = 0; row < _proc_side; row++) {
            for (int col = 0; col < _proc_side; col++) {
                coords[0] = row;
                coords[1] = col;
                int orank;
                MPI_Cart_rank(comm, coords, &orank);  // Given Cartesian coordinates, get the ranks
                other_ranks[row][col] = orank;
            }
        }

        gaussian_pulse_init(num_threads);
    }

    /**
     * @brief Steps through the simulation iterations, assuming constant velocity field.
     * 
     * @param u The velocity in x direction
     * @param v The velocity in y direction
     * @param dt Delta t - how much time shoud pass in one iteration
     * @param iter_num Number of iterations to process
     * @param num_threads Number of threads to use for processing
     */
    void step(double u, double v, double dt, unsigned int iter_num,
              int num_threads = 1) {
        int const local_start = BR;
        int const local_end = N + BR;

        double const rc_multiple = (dt * (-1.0)) / (2.0 * dx);

#pragma omp parallel default(none) shared(iter_num, u, v, rc_multiple, c_curr, c_next, local_start, local_end) num_threads(num_threads)
        {
            for (unsigned int iter = 0; iter < iter_num; iter++) {
#pragma omp for schedule(static)
                for (int i = local_start; i < local_end; i++) {
                    for (int j = local_start; j < local_end; j++)
                        c_next[i][j] =
                            lax_method(c_curr[i - 1][j], c_curr[i + 1][j],
                                       c_curr[i][j - 1], c_curr[i][j + 1], u, v,
                                       rc_multiple);
                    row_to_east_west_buffer(i, local_start);
                }
                boundary_passing(local_start, local_end);
            }
        }
    }

    /**
     * @brief Implements << operator to persist field values
     * 
     * @param stream The ostream to output the current state of the field
     * @param f The Field object
     * @return std::ostream& 
     */
    friend std::ostream& operator<<(std::ostream& stream, Field const& f) {
        stream << std::scientific;

        std::vector<double> buffer(f.N, 0.0);

        for (int row = 0; row < f.proc_side; row++) {
            for (unsigned int subrow = 0; subrow < f.N; subrow++) {
                for (int col = 0; col < f.proc_side; col++) {
                    if (f.is_root()) {
                        auto comma_or_newline =
                            (col + 1 == f.proc_side) ? "\n" : ",";
                        if (row == 0 && col == 0) {
                            auto& line = f.c_curr[subrow + f.BR];
                            std::copy(
                                std::next(line.begin(), f.BR),
                                std::prev(line.end(), f.BR + 1),
                                std::ostream_iterator<double>(stream, ","));
                            stream << line[f.N + f.BR - 1] << comma_or_newline;
                        }
                        else {
                            MPI_Recv(&(buffer[0]), f.N, MPI_DOUBLE,
                                     f.other_ranks[row][col], 0, f.comm,
                                     MPI_STATUS_IGNORE);
                            std::copy(
                                buffer.begin(), std::prev(buffer.end(), 1),
                                std::ostream_iterator<double>(stream, ","));
                            stream << buffer.back() << comma_or_newline;
                        }
                    }
                    else if (f.is_my_coord(row, col)) {
                        auto& line = f.c_curr[subrow + f.BR];
                        std::copy(std::next(line.begin(), f.BR),
                                  std::prev(line.end(), f.BR), buffer.begin());
                        MPI_Send(&(buffer[0]), f.N, MPI_DOUBLE, 0, 0, f.comm);
                    }
                    MPI_Barrier(f.comm);
                }
            }
        }
        return stream;
    }

    void distributed_write(std::string const& filename) {
        std::ofstream output;
        output.open(filename);
        output << *this;
        if (is_root()) output << std::endl;
        output.close();
    }

    void single_write(std::string const& filename) {
        std::ofstream output;
        output.open(filename + "_" + std::to_string(mpii) + "_" +
                    std::to_string(mpij) + ".csv");
        int const end_index = static_cast<int>(N + (2 * BR));
        for (int i = 0; i < end_index; i++) {
            auto& line = c_curr[i];
            std::copy(line.begin(), line.end(),
                      std::ostream_iterator<double>(output, ","));
            output << "\n";
        }
        output.close();
    }

   protected:
    std::vector<std::vector<double>> c_curr;
    std::vector<std::vector<double>> c_next;
    std::vector<double> buffer_east;
    std::vector<double> buffer_west;
    inline bool is_my_coord(int i, int j) const {
        return ((mpii == i) && (mpij == j));
    }

    inline bool is_root() const { return ((mpii == 0) && (mpij == 0)); }

    /* Convert raw local matrix index (including ghost cells) to actual indices
     */
    inline int get_i_effective(int i) {
        return (i + starti - BR + N_global) % N_global;
    }

    inline int get_j_effective(int j) {
        return (j + startj - BR + N_global) % N_global;
    }

    /**
     * @brief Handles copying the values to the east and west buffer, which we will later use to send to other ranks
     * 
     * If BR = 1, it will just copy the first value of the current row to the west buffer,
     * and the last value of the current row to the east buffer
     */
    inline void row_to_east_west_buffer(int const i, int const local_start) {
        int buffer_index = BR * (i - local_start);
        auto& line = c_next[i];
        std::copy(std::next(line.begin(), BR), std::next(line.begin(), BR + BR),
                  std::next(buffer_west.begin(), buffer_index));
        std::copy(std::next(line.begin(), N), std::next(line.begin(), N + BR),
                  std::next(buffer_east.begin(), buffer_index));
    }

    inline void boundary_passing(int const local_start, int const local_end) {
#pragma omp single
        {
            /* Get boudaries to c_next */
            int south, north;
            MPI_Status Status;
            // Gets ranks north and south
            MPI_Cart_shift(comm, 0, 1, &south, &north);

            for (unsigned int i = 0; i < BR; i++) {
                std::size_t const bottom_row_index = BR + N + i;

                // Sends the data north and receives data from the south
                MPI_Sendrecv(&c_next[i+N][BR], N, MPI_DOUBLE, north, 0, &c_next[i][BR], N, MPI_DOUBLE, south, 0, comm, &Status);
                
                // Sends the data south and receives data from the north
                MPI_Sendrecv(&c_next[bottom_row_index - N][BR], N, MPI_DOUBLE, south, 0, &c_next[bottom_row_index][BR], N, MPI_DOUBLE, north, 0, comm, &Status);
            }
            
            // Gets ranks east and west
            int east, west;
            MPI_Cart_shift(comm, 1, 1, &west, &east);

            // Sends the buffer data to the east and receive from the west
            MPI_Sendrecv_replace(&(buffer_east[0]), N * BR, MPI_DOUBLE, east, 0, west, 0, comm, &Status);

            // Sends the buffer data to the west and receive from the east
            MPI_Sendrecv_replace(&(buffer_west[0]), N * BR, MPI_DOUBLE, west, 0, east, 0, comm, &Status);
            c_curr.swap(c_next);
        }
        /* Implicit barrier */
#pragma omp for schedule(static)
        for (int i = local_start; i < local_end; i++) {
            int const buffer_index = BR * (i - local_start);
            auto& line = c_curr[i];
            std::copy(std::next(buffer_west.begin(), buffer_index),
                      std::next(buffer_west.begin(), buffer_index + BR),
                      std::prev(line.end(), BR));
            std::copy(std::next(buffer_east.begin(), buffer_index),
                      std::next(buffer_east.begin(), buffer_index + BR),
                      line.begin());
        }
    }

    void gaussian_pulse_init(int num_threads = 1) {
        /* const variables shared to omp automatically */
        double const spread2 = 2 * pow(domain_length_global / 4, 2);
        double const center_x = domain_length_global / 2;
        double const center_y = domain_length_global / 2;
        int const end_index = static_cast<int>(N + (2 * BR));

#pragma omp parallel for default(none) shared(c_curr, spread2, center_x, center_y, end_index, starti, startj) num_threads(num_threads) schedule(static)
        for (int i = 0; i < end_index; i++) {
            auto& line = c_curr[i];

            int i_effective = get_i_effective(i);
            double i_component =
                pow((dx * static_cast<double>(i_effective)) - center_x, 2);
            line.clear();
            line.reserve(N + (2 * BR));
            for (int j = 0; j < end_index; j++) {
                int j_effective = get_j_effective(j);
                double exponent =
                    (i_component +
                     pow((dx * static_cast<double>(j_effective)) - center_y,
                         2)) /
                    spread2;
                line.push_back(exp(exponent * -1.0));
            }
        }
    }
};
}  // namespace buildProject

#endif
