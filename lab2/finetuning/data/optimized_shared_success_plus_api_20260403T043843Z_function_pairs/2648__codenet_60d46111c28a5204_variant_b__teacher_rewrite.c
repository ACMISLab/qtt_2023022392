/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2648
 * Dataset record id: teacher::codenet_60d46111c28a5204_variant_b::grounded_direct_v1
 * sample_id: codenet_60d46111c28a5204_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
unsigned long long accumulate_prime_neighborhoods(const int *matrix, int rows, int cols) {
    if (matrix == 0 || rows < 3 || cols < 3) {
        return 0ULL;
    }

    unsigned long long total = 0ULL;

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int center = matrix[r * cols + c];
            if (center < 3 || (center & 1) == 0) {
                continue;
            }

            int is_prime = 1;
            for (int d = 3; (long long)d * d <= (long long)center; d += 2) {
                if (center % d == 0) {
                    is_prime = 0;
                    break;
                }
            }

            if (is_prime) {
                unsigned long long block_sum = 0ULL;
                for (int dr = -1; dr <= 1; ++dr) {
                    for (int dc = -1; dc <= 1; ++dc) {
                        block_sum += (unsigned long long)matrix[(r + dr) * cols + (c + dc)];
                    }
                }
                total += block_sum;
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned long long accumulate_prime_neighborhoods(const int *matrix, int rows, int cols) {
    if (matrix == 0 || rows < 3 || cols < 3) {
        return 0ULL;
    }

    int inner = cols - 2;
    unsigned long row_above[cols];
    unsigned long row_center[cols];
    unsigned long row_below[cols];
    unsigned long prime_mask[cols - 2];

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)inner);
    vuint64m1_t total_v = __riscv_vmv_v_x_u64m1(0ULL, vlmax);

    for (int r = 1; r < rows - 1; ++r) {
        const int *pm1 = matrix + (r - 1) * cols;
        const int *p0 = matrix + r * cols;
        const int *pp1 = matrix + (r + 1) * cols;

        for (int j = 0; j < cols; ++j) {
            row_above[j] = (unsigned long)pm1[j];
            row_center[j] = (unsigned long)p0[j];
            row_below[j] = (unsigned long)pp1[j];
        }

        for (int c = 1; c < cols - 1; ++c) {
            int center = p0[c];
            if (center < 3 || (center & 1) == 0) {
                prime_mask[c - 1] = 0ULL;
                continue;
            }

            int is_prime = 1;
            for (int d = 3; (long long)d * (long long)d <= (long long)center; d += 2) {
                if (center % d == 0) {
                    is_prime = 0;
                    break;
                }
            }
            prime_mask[c - 1] = (unsigned long)is_prime;
        }

        int idx = 0;
        while (idx < inner) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(inner - idx));

            vuint64m1_t pm = __riscv_vle64_v_u64m1(prime_mask + idx, vl);
            vbool64_t keep = __riscv_vmsne_vx_u64m1_b64(pm, 0UL, vl);

            const unsigned long *ra = row_above + idx;
            const unsigned long *rc = row_center + idx;
            const unsigned long *rb = row_below + idx;

            vuint64m1_t a0 = __riscv_vle64_v_u64m1(ra, vl);
            vuint64m1_t a1 = __riscv_vle64_v_u64m1(ra + 1, vl);
            vuint64m1_t a2 = __riscv_vle64_v_u64m1(ra + 2, vl);

            vuint64m1_t b0 = __riscv_vle64_v_u64m1(rc, vl);
            vuint64m1_t b1 = __riscv_vle64_v_u64m1(rc + 1, vl);
            vuint64m1_t b2 = __riscv_vle64_v_u64m1(rc + 2, vl);

            vuint64m1_t c0 = __riscv_vle64_v_u64m1(rb, vl);
            vuint64m1_t c1 = __riscv_vle64_v_u64m1(rb + 1, vl);
            vuint64m1_t c2 = __riscv_vle64_v_u64m1(rb + 2, vl);

            vuint64m1_t s = __riscv_vadd_vv_u64m1(a0, a1, vl);
            s = __riscv_vadd_vv_u64m1(s, a2, vl);
            s = __riscv_vadd_vv_u64m1(s, b0, vl);
            s = __riscv_vadd_vv_u64m1(s, b1, vl);
            s = __riscv_vadd_vv_u64m1(s, b2, vl);
            s = __riscv_vadd_vv_u64m1(s, c0, vl);
            s = __riscv_vadd_vv_u64m1(s, c1, vl);
            s = __riscv_vadd_vv_u64m1(s, c2, vl);

            total_v = __riscv_vadd_vv_u64m1_m(keep, total_v, s, vl);
            idx += (int)vl;
        }
    }

    __riscv_vsetvl_e64m1(vlmax);
    vuint64m1_t z = __riscv_vmv_v_x_u64m1(0ULL, vlmax);
    vuint64m1_t red = __riscv_vredsum_vs_u64m1_u64m1(total_v, z, vlmax);
    return (unsigned long long)__riscv_vmv_x_s_u64m1_u64(red);
}
