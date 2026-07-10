/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2989
 * Dataset record id: teacher::codenet_6eebe138ae584cf6_variant_b::grounded_direct_v1
 * sample_id: codenet_6eebe138ae584cf6_variant_b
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
int sieve_inspired_block_neighborhood(const int *input, int rows, int cols, int max_value, int *is_prime, int *output) {
    if (!input || !is_prime || !output || rows <= 0 || cols <= 0 || max_value < 0) {
        return 0;
    }

    for (int v = 0; v <= max_value; ++v) {
        is_prime[v] = 1;
    }
    is_prime[0] = 0;
    if (max_value >= 1) {
        is_prime[1] = 0;
    }

    int prime_count = 0;
    for (int i = 2; i <= max_value; ++i) {
        if (!is_prime[i]) {
            continue;
        }
        ++prime_count;
        for (int j = i + i; j <= max_value; j += i) {
            is_prime[j] = 0;
        }
    }

    int prime_cells = 0;
    for (int br = 0; br < rows; br += 2) {
        int r_end = br + 2;
        if (r_end > rows) {
            r_end = rows;
        }
        for (int bc = 0; bc < cols; bc += 2) {
            int c_end = bc + 2;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                int row_base = r * cols;
                for (int c = bc; c < c_end; ++c) {
                    int sum = 0;
                    for (int rr = r - 1; rr <= r + 1; ++rr) {
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }
                        int nrow_base = rr * cols;
                        for (int cc = c - 1; cc <= c + 1; ++cc) {
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            int value = input[nrow_base + cc];
                            long long abs_value = value;
                            if (abs_value < 0) {
                                abs_value = -abs_value;
                            }
                            if (abs_value <= max_value && is_prime[(int)abs_value]) {
                                sum += value;
                            }
                        }
                    }

                    output[row_base + c] = sum;

                    int center = input[row_base + c];
                    long long abs_center = center;
                    if (abs_center < 0) {
                        abs_center = -abs_center;
                    }
                    if (abs_center <= max_value && is_prime[(int)abs_center]) {
                        ++prime_cells;
                    }
                }
            }
        }
    }

    return prime_cells + prime_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_inspired_block_neighborhood(const int *input, int rows, int cols, int max_value, int *is_prime, int *output)
{
    if (!input || !is_prime || !output || rows <= 0 || cols <= 0 || max_value < 0) {
        return 0;
    }

    int total = max_value + 1;
    int idx = 0;
    while (idx < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
        vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(is_prime + idx), ones, vl);
        idx += (int)vl;
    }
    is_prime[0] = 0;
    if (max_value >= 1) {
        is_prime[1] = 0;
    }

    int prime_count = 0;
    for (int i = 2; i <= max_value; ++i) {
        if (!is_prime[i]) {
            continue;
        }
        ++prime_count;
        for (int j = i + i; j <= max_value; j += i) {
            is_prime[j] = 0;
        }
    }

    int prime_cells = 0;
    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vsum = vzero;

            for (int rr = r - 1; rr <= r + 1; ++rr) {
                if (rr < 0 || rr >= rows) {
                    continue;
                }

                const int base = rr * cols + c;
                const int left_in = (c > 0) ? input[rr * cols + c - 1] : 0;
                const int right_in = ((size_t)c + vl < (size_t)cols) ? input[rr * cols + c + (int)vl] : 0;

                const vint32m1_t vmid = __riscv_vle32_v_i32m1((const int32_t *)(input + base), vl);
                const vint32m1_t vleft = __riscv_vslide1up_vx_i32m1(vmid, left_in, vl);
                const vint32m1_t vright = __riscv_vslide1down_vx_i32m1(vmid, right_in, vl);

                for (int which = 0; which < 3; ++which) {
                    const vint32m1_t vval = (which == 0) ? vleft : (which == 1) ? vmid : vright;
                    const vint32m1_t vsign = __riscv_vsra_vx_i32m1(vval, 31, vl);
                    const vint32m1_t vabs = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vval, vsign, vl), vsign, vl);

                    const vbool32_t m_nonneg = __riscv_vmsge_vx_i32m1_b32(vabs, 0, vl);
                    const vbool32_t m_lemax = __riscv_vmsle_vx_i32m1_b32(vabs, max_value, vl);
                    const vbool32_t m_in = __riscv_vmand_mm_b32(m_nonneg, m_lemax, vl);

                    const vint32m1_t vabs_safe = __riscv_vmerge_vvm_i32m1(vzero, vabs, m_in, vl);
                    const vuint32m1_t voffsets = __riscv_vreinterpret_v_i32m1_u32m1(__riscv_vsll_vx_i32m1(vabs_safe, 2, vl));
                    const vint32m1_t vprime = __riscv_vluxei32_v_i32m1((const int32_t *)is_prime, voffsets, vl);
                    const vbool32_t m_prime = __riscv_vmand_mm_b32(m_in, __riscv_vmsne_vx_i32m1_b32(vprime, 0, vl), vl);

                    const vint32m1_t vfiltered = __riscv_vmerge_vvm_i32m1(vzero, vval, m_prime, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vfiltered, vl);

                    if (rr == r && which == 1) {
                        prime_cells += (int)__riscv_vcpop_m_b32(m_prime, vl);
                    }
                }
            }

            __riscv_vse32_v_i32m1((int32_t *)(output + row_base + c), vsum, vl);
            c += (int)vl;
        }
    }

    return prime_cells + prime_count;
}
