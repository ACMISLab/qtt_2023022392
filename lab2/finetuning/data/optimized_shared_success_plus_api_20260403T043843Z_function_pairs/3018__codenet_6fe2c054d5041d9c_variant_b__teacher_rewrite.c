/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3018
 * Dataset record id: teacher::codenet_6fe2c054d5041d9c_variant_b::grounded_direct_v1
 * sample_id: codenet_6fe2c054d5041d9c_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
 * profile_bucket: mat2d_int
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
int compute_frontier_band_energy(const int *matrix, int rows, int cols, int target, int radius, int *frontier, int *energy) {
    int r, c, rr;
    int total_energy = 0;

    if (matrix == 0 || frontier == 0 || energy == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }
    if (radius < 0) {
        radius = 0;
    }

    for (r = 0; r < rows; ++r) {
        const int *row = matrix + r * cols;
        int pos = -1;

        if (row[0] <= target) {
            int lo = 0;
            int hi = cols - 1;

            while (hi - lo > 1) {
                int mid = lo + (hi - lo) / 2;
                if (row[mid] <= target) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }

            if (row[hi] <= target) {
                pos = hi;
            } else {
                pos = lo;
            }
        }

        frontier[r] = pos;
    }

    for (r = 0; r < rows; ++r) {
        int e = 0;
        int left, right;

        if (frontier[r] < 0) {
            energy[r] = 0;
            continue;
        }

        left = frontier[r] - radius;
        right = frontier[r] + radius;
        if (left < 0) {
            left = 0;
        }
        if (right >= cols) {
            right = cols - 1;
        }

        for (rr = r - 1; rr <= r + 1; ++rr) {
            const int *nrow;
            if (rr < 0 || rr >= rows) {
                continue;
            }
            nrow = matrix + rr * cols;

            for (c = left; c <= right; ++c) {
                if (nrow[c] <= target) {
                    ++e;
                }
            }
        }

        energy[r] = e;
        total_energy += e;
    }

    return total_energy;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_frontier_band_energy(const int *matrix, int rows, int cols, int target, int radius, int *frontier, int *energy)
{
    int r, c, rr;
    int total_energy = 0;

    if (matrix == 0 || frontier == 0 || energy == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }
    if (radius < 0) {
        radius = 0;
    }

    for (r = 0; r < rows; ++r) {
        const int *row = matrix + r * cols;
        int pos = -1;

        if (row[0] <= target) {
            int lo = 0;
            int hi = cols - 1;

            while (hi - lo > 1) {
                int mid = lo + (hi - lo) / 2;
                if (row[mid] <= target) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }

            if (row[hi] <= target) {
                pos = hi;
            } else {
                pos = lo;
            }
        }

        frontier[r] = pos;
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m1();

    for (r = 0; r < rows; ++r) {
        int e = 0;
        int left, right;

        if (frontier[r] < 0) {
            energy[r] = 0;
            continue;
        }

        left = frontier[r] - radius;
        right = frontier[r] + radius;
        if (left < 0) {
            left = 0;
        }
        if (right >= cols) {
            right = cols - 1;
        }

        vuint32m1_t acc = __riscv_vmv_v_x_u32m1(0, vlmax);

        for (rr = r - 1; rr <= r + 1; ++rr) {
            const int *nrow;
            if (rr < 0 || rr >= rows) {
                continue;
            }
            nrow = matrix + rr * cols;

            c = left;
            while (c <= right) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(right - c + 1));
                vint32m1_t v = __riscv_vle32_v_i32m1(nrow + c, vl);

                vbool32_t mask = __riscv_vmsle_vx_i32m1_b32(v, target, vl);
                vuint32m1_t zero = __riscv_vmv_v_x_u32m1(0, vl);
                vuint32m1_t inc = __riscv_vmerge_vxm_u32m1(zero, 1u, mask, vl);
                acc = __riscv_vadd_vv_u32m1(acc, inc, vl);

                c += (int)vl;
            }
        }

        vuint32m1_t red = __riscv_vredsum_vs_u32m1_u32m1(acc, __riscv_vmv_v_x_u32m1(0, vlmax), vlmax);
        e = (int)__riscv_vmv_x_s_u32m1_u32(red);
        energy[r] = e;
        total_energy += e;
    }

    return total_energy;
}
