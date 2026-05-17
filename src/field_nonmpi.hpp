#ifndef BUILDPROJ_FIELD_H_
#define BUILDPROJ_FIELD_H_
#include <omp.h>

#include <cassert>
#include <cmath>
#include <cstdlib>
#include <ios>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <vector>

namespace buildProject {

class Field {
   public:
    unsigned int const N;  // Length of each side of the mesh
    unsigned int const BR = 1;  // Size of boundary
    double const domain_length;  // Physical Cartesian domain length
    double const dx;  // Length each square in the mesh represents

    /**
     * @brief Construct a new Field object.
     * 
     * @param _N Length of each side of the mesh
     * @param _domain_length Physical Cartesian domain length
     * @param num_threads Number of threads to use for initializing the initial Gaussian pulse
     */
    Field(unsigned int _N, double _domain_length, int num_threads = 1)
        : N(_N),
          domain_length(_domain_length),
          dx(_domain_length / static_cast<double>(_N)),
          c_curr(_N + (2 * BR)), 
          c_next(_N + (2 * BR), std::vector<double>(_N + (2 * BR), 0.0)) {
        if (_N <= 0)
            throw std::invalid_argument("N must be greater than zero.");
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
    void step(
        double u,
        double v,
        double dt,
        unsigned int iter_num,
        int num_threads = 1
    ) {
        int const global_start = BR;
        int const global_end = N + BR;

        double const rc_multiple = (dt * (-1.0)) / (2.0 * dx);
        
        for (unsigned int iter = 0; iter < iter_num; iter++) {
            for (int i = global_start; i < global_end; i++) {
                for (int j = global_start; j < global_end; j++) {
                    c_next[i][j] = 0;
                }
                // Takes care of east-west wraparound boundary condition
                auto& line = c_next[i];
                std::copy(std::next(line.begin(), N),
                            std::next(line.begin(), N + BR), line.begin());
                std::copy(std::next(line.begin(), BR),
                            std::next(line.begin(), BR + BR),
                            std::next(line.begin(), N + BR));
            }
            {
                // This should be only done by a single core
                // North-south boundary condition
                for (unsigned int i = 0; i < BR; i++) {
                    c_next[i].assign(c_next[i + N].begin(),
                                        c_next[i + N].end());
                    std::size_t bottom_row_index = BR + N + i;
                    c_next[bottom_row_index].assign(
                        c_next[bottom_row_index - N].begin(),
                        c_next[bottom_row_index - N].end());
                }
                c_curr.swap(c_next);
            }
            /* Implicit barrier */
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
        unsigned int const brange = f.BR;
        unsigned int const end = f.N + f.BR;
        for (unsigned int i = brange; i < end; i++) {
            auto& line = f.c_curr[i];
            std::copy(std::next(line.begin(), f.BR),
                      std::prev(line.end(), f.BR + 1),
                      std::ostream_iterator<double>(stream, ","));
            stream << line[end - 1] << "\n";
        }
        return stream;
    }

   protected:
    std::vector<std::vector<double>> c_curr;
    std::vector<std::vector<double>> c_next;

    /**
     * @brief Initializes the field to a Gaussian pulse.
     * 
     * @param num_threads The number of threads to use for initializing.
     */
    void gaussian_pulse_init(int num_threads = 1) {
        /* const variables shared to omp automatically */
        double const spread2 = 2 * pow(domain_length / 4, 2);
        double const center_x = domain_length / 2;
        double const center_y = domain_length / 2;
        std::size_t const line_size = c_curr.size();

#pragma omp parallel for default(none) shared(c_curr, spread2, center_x, center_y, line_size) num_threads(num_threads) schedule(static)
        for (unsigned int i = 0; i < N; i++) {
            auto& line = c_curr[i + BR];
            double i_component =
                pow((dx * static_cast<double>(i)) - center_x, 2);
            line.clear();
            line.reserve(N + (2 * BR));
            line.insert(line.end(), BR, 0.0);
            for (unsigned int j = 0; j < N; j++) {
                double exponent =
                    (i_component +
                     pow((dx * static_cast<double>(j)) - center_y, 2)) /
                    spread2;
                line.push_back(exp(exponent * -1.0));
            }
            std::copy(std::next(line.begin(), N),
                      std::next(line.begin(), N + BR), line.begin());
            std::copy(std::next(line.begin(), BR),
                      std::next(line.begin(), BR + BR),
                      std::back_inserter(line));
            assert((line.size() == line_size) && "Initialization to N * N");
        }
        for (unsigned int i = 0; i < BR; i++) {
            c_curr[i].assign(c_curr[i + N].begin(), c_curr[i + N].end());
            std::size_t bottom_row_index = BR + N + i;
            c_curr[bottom_row_index].assign(
                c_curr[bottom_row_index - N].begin(),
                c_curr[bottom_row_index - N].end());
        }
    }
};
}  // namespace buildProject

#endif
