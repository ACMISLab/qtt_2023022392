/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1952
 * Dataset record id: teacher::codenet_46a047f4542fe74f_variant_b::grounded_direct_v1
 * sample_id: codenet_46a047f4542fe74f_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int build_prime_rank_neighbor_map(const int *matrix, int rows, int cols, int max_value, int *prime_rank, int *neighbor_map)
{
    int i, j, k, prime_count = 0;
    if (rows <= 0 || cols <= 0 || max_value < 0) {
        return 0;
    }

    for (i = 0; i <= max_value; ++i) {
        prime_rank[i] = 1;
    }
    if (max_value >= 0) {
        prime_rank[0] = 0;
    }
    if (max_value >= 1) {
        prime_rank[1] = 0;
    }

    for (i = 2; i <= max_value; ++i) {
        if (prime_rank[i] != 0) {
            prime_rank[i] = ++prime_count;
            for (j = i + i; j <= max_value; j += i) {
                prime_rank[j] = 0;
            }
        }
    }

    for (i = 0; i < rows; ++i) {
        for (j = 0; j < cols; ++j) {
            int acc = 0;
            int r0 = i > 0 ? i - 1 : i;
            int r1 = i + 1 < rows ? i + 1 : i;
            int c0 = j > 0 ? j - 1 : j;
            int c1 = j + 1 < cols ? j + 1 : j;

            for (k = r0; k <= r1; ++k) {
                int c;
                for (c = c0; c <= c1; ++c) {
                    long long v;
                    if (k == i && c == j) {
                        continue;
                    }
                    v = matrix[k * cols + c];
                    if (v < 0) {
                        v = -v;
                    }
                    if (v <= (long long)max_value) {
                        acc += prime_rank[(int)v];
                    }
                }
            }
            neighbor_map[i * cols + j] = acc;
        }
    }

    return prime_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_prime_rank_neighbor_map(const int *matrix, int rows, int cols, int max_value, int *prime_rank, int *neighbor_map)
{
    int i, j, k, prime_count = 0;
    if (rows <= 0 || cols <= 0 || max_value < 0) {
        return 0;
    }

    {
        size_t n = (size_t)max_value + 1;
        size_t idx = 0;
        while (idx < n) {
            size_t vl = __riscv_vsetvl_e32m1(n - idx);
            vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
            __riscv_vse32_v_i32m1((int32_t *)(prime_rank + idx), ones, vl);
            idx += vl;
        }
    }

    prime_rank[0] = 0;
    if (max_value >= 1) {
        prime_rank[1] = 0;
    }

    for (i = 2; i <= max_value; ++i) {
        if (prime_rank[i] != 0) {
            prime_rank[i] = ++prime_count;
            for (j = i + i; j <= max_value; j += i) {
                prime_rank[j] = 0;
            }
        }
    }

    for (i = 0; i < rows; ++i) {
        int *out_row = neighbor_map + (size_t)i * (size_t)cols;
        int r0 = (i > 0) ? (i - 1) : i;
        int r1 = (i + 1 < rows) ? (i + 1) : i;
        int rank_row[cols];

        {
            size_t idx = 0;
            while (idx < (size_t)cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)cols - idx);
                vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1((int32_t *)(out_row + idx), zero, vl);
                idx += vl;
            }
        }

        for (k = r0; k <= r1; ++k) {
            const int *row_ptr = matrix + (size_t)k * (size_t)cols;

            for (j = 0; j < cols; ++j) {
                long long v = (long long)row_ptr[j];
                if (v < 0) {
                    v = -v;
                }
                if (v <= (long long)max_value) {
                    rank_row[j] = prime_rank[(int)v];
                } else {
                    rank_row[j] = 0;
                }
            }

            if (cols == 1) {
                out_row[0] += rank_row[0];
            } else {
                out_row[0] += rank_row[0] + rank_row[1];
                out_row[cols - 1] += rank_row[cols - 2] + rank_row[cols - 1];
            }

            if (cols > 2) {
                size_t done = 0;
                size_t interior = (size_t)cols - 2;
                while (done < interior) {
                    size_t vl = __riscv_vsetvl_e32m1(interior - done);
                    size_t base = 1 + done;

                    vint32m1_t vlft = __riscv_vle32_v_i32m1((const int32_t *)(rank_row + base - 1), vl);
                    vint32m1_t vmid = __riscv_vle32_v_i32m1((const int32_t *)(rank_row + base), vl);
                    vint32m1_t vrgt = __riscv_vle32_v_i32m1((const int32_t *)(rank_row + base + 1), vl);
                    vint32m1_t vsum = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(vlft, vmid, vl), vrgt, vl);

                    vint32m1_t vacc = __riscv_vle32_v_i32m1((const int32_t *)(out_row + base), vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vsum, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(out_row + base), vacc, vl);

                    done += vl;
                }
            }

            if (k == i) {
                size_t idx = 0;
                while (idx < (size_t)cols) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)cols - idx);
                    vint32m1_t vout = __riscv_vle32_v_i32m1((const int32_t *)(out_row + idx), vl);
                    vint32m1_t vself = __riscv_vle32_v_i32m1((const int32_t *)(rank_row + idx), vl);
                    vout = __riscv_vsub_vv_i32m1(vout, vself, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(out_row + idx), vout, vl);
                    idx += vl;
                }
            }
        }
    }

    return prime_count;
}
