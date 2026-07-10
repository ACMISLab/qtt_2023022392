/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4542
 * Dataset record id: teacher::codenet_af9d021346ce8806_variant_b::grounded_direct_v1
 * sample_id: codenet_af9d021346ce8806_variant_b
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
unsigned long long matrix_neighbor_gcd_accumulate(const unsigned long long *matrix, int rows, int cols, int stride) {
    if (matrix == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return 0ULL;
    }

    unsigned long long total = 0ULL;
    int r = 0;
    while (r < rows) {
        const unsigned long long *row_ptr = matrix + r * stride;
        int c = 0;
        while (c < cols) {
            unsigned long long center = row_ptr[c];

            if (c + 1 < cols) {
                unsigned long long a = center;
                unsigned long long b = row_ptr[c + 1];
                while (a != 0ULL && b != 0ULL) {
                    if (a > b) {
                        a -= b;
                    } else {
                        b -= a;
                    }
                }
                total += a + b;
            }

            if (r + 1 < rows) {
                unsigned long long a = center;
                unsigned long long b = matrix[(r + 1) * stride + c];
                while (a != 0ULL && b != 0ULL) {
                    if (a > b) {
                        a -= b;
                    } else {
                        b -= a;
                    }
                }
                total += a + b;
            }

            c++;
        }
        r++;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned long long matrix_neighbor_gcd_accumulate(const unsigned long long *matrix, int rows, int cols, int stride)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return 0ULL;
    }

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)cols);
    vuint64m1_t vacc_total = __riscv_vmv_v_x_u64m1(0, vlmax);

    for (int r = 0; r < rows; ++r) {
        const uint64_t *row_ptr = (const uint64_t *)(matrix + (size_t)r * (size_t)stride);

        if (cols > 1) {
            int c = 0;
            while (c + 1 < cols) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)((cols - 1) - c));
                vuint64m1_t v_center = __riscv_vle64_v_u64m1(row_ptr + c, vl);
                vuint64m1_t v_right = __riscv_vle64_v_u64m1(row_ptr + c + 1, vl);

                vuint64m1_t a = v_center;
                vuint64m1_t b = v_right;
                while (1) {
                    vbool64_t active = __riscv_vmsne_vx_u64m1_b64(b, 0, vl);
                    if (__riscv_vcpop_m_b64(active, vl) == 0) break;
                    vuint64m1_t r = __riscv_vremu_vv_u64m1_m(active, a, b, vl);
                    a = __riscv_vmerge_vvm_u64m1(a, b, active, vl);
                    b = __riscv_vmerge_vvm_u64m1(b, r, active, vl);
                }
                vacc_total = __riscv_vadd_vv_u64m1(vacc_total, a, vl);

                c += (int)vl;
            }
        }

        if (r + 1 < rows) {
            const uint64_t *next_row =
                (const uint64_t *)(matrix + (size_t)(r + 1) * (size_t)stride);
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - c));
                vuint64m1_t v_center = __riscv_vle64_v_u64m1(row_ptr + c, vl);
                vuint64m1_t v_down = __riscv_vle64_v_u64m1(next_row + c, vl);

                vuint64m1_t a = v_center;
                vuint64m1_t b = v_down;
                while (1) {
                    vbool64_t active = __riscv_vmsne_vx_u64m1_b64(b, 0, vl);
                    if (__riscv_vcpop_m_b64(active, vl) == 0) break;
                    vuint64m1_t r = __riscv_vremu_vv_u64m1_m(active, a, b, vl);
                    a = __riscv_vmerge_vvm_u64m1(a, b, active, vl);
                    b = __riscv_vmerge_vvm_u64m1(b, r, active, vl);
                }
                vacc_total = __riscv_vadd_vv_u64m1(vacc_total, a, vl);

                c += (int)vl;
            }
        }
    }

    vuint64m1_t vzero = __riscv_vmv_v_x_u64m1(0, vlmax);
    vuint64m1_t vred = __riscv_vredsum_vs_u64m1_u64m1(vacc_total, vzero, vlmax);
    return (unsigned long long)__riscv_vmv_x_s_u64m1_u64(vred);
}
