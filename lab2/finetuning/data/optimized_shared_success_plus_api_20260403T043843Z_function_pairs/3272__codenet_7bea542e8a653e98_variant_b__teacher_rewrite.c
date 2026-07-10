/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3272
 * Dataset record id: teacher::codenet_7bea542e8a653e98_variant_b::grounded_direct_v1
 * sample_id: codenet_7bea542e8a653e98_variant_b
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
void neighborhood_prime_accumulate(const int *matrix, int rows, int cols, int max_value, int *prime_table, int *output) {
    if (rows <= 0 || cols <= 0 || max_value < 0) {
        return;
    }

    for (int i = 0; i <= max_value; ++i) {
        prime_table[i] = 1;
    }
    if (max_value >= 0) {
        prime_table[0] = 0;
    }
    if (max_value >= 1) {
        prime_table[1] = 0;
    }

    for (int p = 2; p <= max_value / p; ++p) {
        if (prime_table[p]) {
            for (int k = p * p; k <= max_value; k += p) {
                prime_table[k] = 0;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int acc = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols || (dr == 0 && dc == 0)) {
                        continue;
                    }
                    int v = matrix[rr * cols + cc];
                    if (v >= 0 && v <= max_value && prime_table[v]) {
                        acc += v;
                    }
                }
            }
            output[r * cols + c] = acc;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_prime_accumulate(const int *matrix, int rows, int cols, int max_value, int *prime_table, int *output) {
    if (rows <= 0 || cols <= 0 || max_value < 0) {
        return;
    }

    {
        int total = max_value + 1;
        int i = 0;
        while (i < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
            vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
            __riscv_vse32_v_i32m1((int32_t *)(prime_table + i), ones, vl);
            i += (int)vl;
        }
    }

    if (max_value >= 0) {
        prime_table[0] = 0;
    }
    if (max_value >= 1) {
        prime_table[1] = 0;
    }

    for (int p = 2; p <= max_value / p; ++p) {
        if (prime_table[p]) {
            for (int k = p * p; k <= max_value; k += p) {
                prime_table[k] = 0;
            }
        }
    }

    const int *prime_base = (const int *)prime_table;
    uint32_t max_u = (uint32_t)max_value;

    for (int r = 0; r < rows; ++r) {
        if (r == 0 || r == rows - 1 || cols <= 2) {
            for (int c = 0; c < cols; ++c) {
                int acc = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols || (dr == 0 && dc == 0)) {
                            continue;
                        }
                        int v = matrix[rr * cols + cc];
                        if (v >= 0 && v <= max_value && prime_table[v]) {
                            acc += v;
                        }
                    }
                }
                output[r * cols + c] = acc;
            }
            continue;
        }

        {
            int c = 0;
            int acc = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols || (dr == 0 && dc == 0)) {
                        continue;
                    }
                    int v = matrix[rr * cols + cc];
                    if (v >= 0 && v <= max_value && prime_table[v]) {
                        acc += v;
                    }
                }
            }
            output[r * cols + c] = acc;
        }

        int c = 1;
        int interior_end = cols - 1;
        while (c < interior_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

            const int *up = matrix + (r - 1) * cols + c;
            const int *mid = matrix + r * cols + c;
            const int *down = matrix + (r + 1) * cols + c;

            vint32m1_t v_up_l = __riscv_vle32_v_i32m1((const int32_t *)(up - 1), vl);
            vint32m1_t v_up_c = __riscv_vle32_v_i32m1((const int32_t *)up, vl);
            vint32m1_t v_up_r = __riscv_vle32_v_i32m1((const int32_t *)(up + 1), vl);

            vint32m1_t v_mid_l = __riscv_vle32_v_i32m1((const int32_t *)(mid - 1), vl);
            vint32m1_t v_mid_r = __riscv_vle32_v_i32m1((const int32_t *)(mid + 1), vl);

            vint32m1_t v_dn_l = __riscv_vle32_v_i32m1((const int32_t *)(down - 1), vl);
            vint32m1_t v_dn_c = __riscv_vle32_v_i32m1((const int32_t *)down, vl);
            vint32m1_t v_dn_r = __riscv_vle32_v_i32m1((const int32_t *)(down + 1), vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vacc = vzero;

            {
                vuint32m1_t vu = __riscv_vreinterpret_v_i32m1_u32m1(v_up_l);
                vbool32_t minrng = __riscv_vmsleu_vx_u32m1_b32(vu, max_u, vl);
                vint32m1_t vbytes = __riscv_vmul_vx_i32m1(v_up_l, 4, vl);
                vuint32m1_t vidx = __riscv_vreinterpret_v_i32m1_u32m1(vbytes);
                vint32m1_t vpt_raw = __riscv_vluxei32_v_i32m1_m(minrng, prime_base, vidx, vl);
                vint32m1_t vpt = __riscv_vmerge_vvm_i32m1(vzero, vpt_raw, minrng, vl);
                vbool32_t mprime = __riscv_vmsne_vx_i32m1_b32(vpt, 0, vl);
                vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vzero, v_up_l, mprime, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vl);
            }
            {
                vuint32m1_t vu = __riscv_vreinterpret_v_i32m1_u32m1(v_up_c);
                vbool32_t minrng = __riscv_vmsleu_vx_u32m1_b32(vu, max_u, vl);
                vint32m1_t vbytes = __riscv_vmul_vx_i32m1(v_up_c, 4, vl);
                vuint32m1_t vidx = __riscv_vreinterpret_v_i32m1_u32m1(vbytes);
                vint32m1_t vpt_raw = __riscv_vluxei32_v_i32m1_m(minrng, prime_base, vidx, vl);
                vint32m1_t vpt = __riscv_vmerge_vvm_i32m1(vzero, vpt_raw, minrng, vl);
                vbool32_t mprime = __riscv_vmsne_vx_i32m1_b32(vpt, 0, vl);
                vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vzero, v_up_c, mprime, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vl);
            }
            {
                vuint32m1_t vu = __riscv_vreinterpret_v_i32m1_u32m1(v_up_r);
                vbool32_t minrng = __riscv_vmsleu_vx_u32m1_b32(vu, max_u, vl);
                vint32m1_t vbytes = __riscv_vmul_vx_i32m1(v_up_r, 4, vl);
                vuint32m1_t vidx = __riscv_vreinterpret_v_i32m1_u32m1(vbytes);
                vint32m1_t vpt_raw = __riscv_vluxei32_v_i32m1_m(minrng, prime_base, vidx, vl);
                vint32m1_t vpt = __riscv_vmerge_vvm_i32m1(vzero, vpt_raw, minrng, vl);
                vbool32_t mprime = __riscv_vmsne_vx_i32m1_b32(vpt, 0, vl);
                vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vzero, v_up_r, mprime, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vl);
            }

            {
                vuint32m1_t vu = __riscv_vreinterpret_v_i32m1_u32m1(v_mid_l);
                vbool32_t minrng = __riscv_vmsleu_vx_u32m1_b32(vu, max_u, vl);
                vint32m1_t vbytes = __riscv_vmul_vx_i32m1(v_mid_l, 4, vl);
                vuint32m1_t vidx = __riscv_vreinterpret_v_i32m1_u32m1(vbytes);
                vint32m1_t vpt_raw = __riscv_vluxei32_v_i32m1_m(minrng, prime_base, vidx, vl);
                vint32m1_t vpt = __riscv_vmerge_vvm_i32m1(vzero, vpt_raw, minrng, vl);
                vbool32_t mprime = __riscv_vmsne_vx_i32m1_b32(vpt, 0, vl);
                vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vzero, v_mid_l, mprime, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vl);
            }
            {
                vuint32m1_t vu = __riscv_vreinterpret_v_i32m1_u32m1(v_mid_r);
                vbool32_t minrng = __riscv_vmsleu_vx_u32m1_b32(vu, max_u, vl);
                vint32m1_t vbytes = __riscv_vmul_vx_i32m1(v_mid_r, 4, vl);
                vuint32m1_t vidx = __riscv_vreinterpret_v_i32m1_u32m1(vbytes);
                vint32m1_t vpt_raw = __riscv_vluxei32_v_i32m1_m(minrng, prime_base, vidx, vl);
                vint32m1_t vpt = __riscv_vmerge_vvm_i32m1(vzero, vpt_raw, minrng, vl);
                vbool32_t mprime = __riscv_vmsne_vx_i32m1_b32(vpt, 0, vl);
                vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vzero, v_mid_r, mprime, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vl);
            }

            {
                vuint32m1_t vu = __riscv_vreinterpret_v_i32m1_u32m1(v_dn_l);
                vbool32_t minrng = __riscv_vmsleu_vx_u32m1_b32(vu, max_u, vl);
                vint32m1_t vbytes = __riscv_vmul_vx_i32m1(v_dn_l, 4, vl);
                vuint32m1_t vidx = __riscv_vreinterpret_v_i32m1_u32m1(vbytes);
                vint32m1_t vpt_raw = __riscv_vluxei32_v_i32m1_m(minrng, prime_base, vidx, vl);
                vint32m1_t vpt = __riscv_vmerge_vvm_i32m1(vzero, vpt_raw, minrng, vl);
                vbool32_t mprime = __riscv_vmsne_vx_i32m1_b32(vpt, 0, vl);
                vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vzero, v_dn_l, mprime, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vl);
            }
            {
                vuint32m1_t vu = __riscv_vreinterpret_v_i32m1_u32m1(v_dn_c);
                vbool32_t minrng = __riscv_vmsleu_vx_u32m1_b32(vu, max_u, vl);
                vint32m1_t vbytes = __riscv_vmul_vx_i32m1(v_dn_c, 4, vl);
                vuint32m1_t vidx = __riscv_vreinterpret_v_i32m1_u32m1(vbytes);
                vint32m1_t vpt_raw = __riscv_vluxei32_v_i32m1_m(minrng, prime_base, vidx, vl);
                vint32m1_t vpt = __riscv_vmerge_vvm_i32m1(vzero, vpt_raw, minrng, vl);
                vbool32_t mprime = __riscv_vmsne_vx_i32m1_b32(vpt, 0, vl);
                vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vzero, v_dn_c, mprime, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vl);
            }
            {
                vuint32m1_t vu = __riscv_vreinterpret_v_i32m1_u32m1(v_dn_r);
                vbool32_t minrng = __riscv_vmsleu_vx_u32m1_b32(vu, max_u, vl);
                vint32m1_t vbytes = __riscv_vmul_vx_i32m1(v_dn_r, 4, vl);
                vuint32m1_t vidx = __riscv_vreinterpret_v_i32m1_u32m1(vbytes);
                vint32m1_t vpt_raw = __riscv_vluxei32_v_i32m1_m(minrng, prime_base, vidx, vl);
                vint32m1_t vpt = __riscv_vmerge_vvm_i32m1(vzero, vpt_raw, minrng, vl);
                vbool32_t mprime = __riscv_vmsne_vx_i32m1_b32(vpt, 0, vl);
                vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vzero, v_dn_r, mprime, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vl);
            }

            __riscv_vse32_v_i32m1((int32_t *)(output + r * cols + c), vacc, vl);

            c += (int)vl;
        }

        {
            int c_last = cols - 1;
            int acc = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c_last + dc;
                    if (cc < 0 || cc >= cols || (dr == 0 && dc == 0)) {
                        continue;
                    }
                    int v = matrix[rr * cols + cc];
                    if (v >= 0 && v <= max_value && prime_table[v]) {
                        acc += v;
                    }
                }
            }
            output[r * cols + c_last] = acc;
        }
    }
}
