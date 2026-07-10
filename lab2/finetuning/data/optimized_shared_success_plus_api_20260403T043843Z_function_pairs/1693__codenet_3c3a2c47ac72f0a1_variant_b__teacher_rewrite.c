/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1693
 * Dataset record id: teacher::codenet_3c3a2c47ac72f0a1_variant_b::grounded_direct_v1
 * sample_id: codenet_3c3a2c47ac72f0a1_variant_b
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
void build_digit_neighborhood_map(int rows, int cols, const long long matrix[rows][cols], int digit_sum[rows][cols]) {
    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int acc = 0;
            int rr = r - 1;
            while (rr <= r + 1) {
                if (rr >= 0 && rr < rows) {
                    int cc = c - 1;
                    while (cc <= c + 1) {
                        if (cc >= 0 && cc < cols) {
                            long long v = matrix[rr][cc];
                            unsigned long long mag;
                            unsigned long long div = 10ULL;
                            int digits = 1;

                            if (v < 0) {
                                mag = (unsigned long long)(-(v + 1LL)) + 1ULL;
                            } else {
                                mag = (unsigned long long)v;
                            }

                            while (mag / div != 0ULL) {
                                digits++;
                                div *= 10ULL;
                            }
                            acc += digits;
                        }
                        cc++;
                    }
                }
                rr++;
            }
            digit_sum[r][c] = acc;
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_digit_neighborhood_map(int rows, int cols, const long long matrix[rows][cols], int digit_sum[rows][cols])
{
    for (int r = 0; r < rows; ++r) {
        if (cols > 0) {
            int acc = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                if (rr < 0 || rr >= rows) continue;
                for (int cc = -1; cc <= 1; ++cc) {
                    int cidx = cc;
                    if (cidx < 0 || cidx >= cols) continue;
                    long long v = matrix[rr][cidx];
                    unsigned long long mag = (v < 0) ? (unsigned long long)(-(v + 1LL)) + 1ULL : (unsigned long long)v;
                    unsigned long long div = 10ULL;
                    int digits = 1;
                    while (mag / div != 0ULL) {
                        ++digits;
                        div *= 10ULL;
                    }
                    acc += digits;
                }
            }
            digit_sum[r][0] = acc;
        }

        if (cols > 1) {
            int c0 = cols - 1;
            int acc = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                if (rr < 0 || rr >= rows) continue;
                for (int cc = c0 - 1; cc <= c0 + 1; ++cc) {
                    if (cc < 0 || cc >= cols) continue;
                    long long v = matrix[rr][cc];
                    unsigned long long mag = (v < 0) ? (unsigned long long)(-(v + 1LL)) + 1ULL : (unsigned long long)v;
                    unsigned long long div = 10ULL;
                    int digits = 1;
                    while (mag / div != 0ULL) {
                        ++digits;
                        div *= 10ULL;
                    }
                    acc += digits;
                }
            }
            digit_sum[r][c0] = acc;
        }

        if (cols <= 2) continue;

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)((cols - 1) - c));
            vint32mf2_t vacc = __riscv_vmv_v_x_i32mf2(0, vl);

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) continue;

                for (int dc = -1; dc <= 1; ++dc) {
                    const int64_t *base = (const int64_t *)&matrix[rr][c + dc];
                    vint64m1_t vv = __riscv_vle64_v_i64m1(base, vl);

                    vint64m1_t sign = __riscv_vsra_vx_i64m1(vv, 63, vl);
                    vint64m1_t mag_i64 =
                        __riscv_vsub_vv_i64m1(__riscv_vxor_vv_i64m1(vv, sign, vl), sign, vl);
                    vuint64m1_t mag = __riscv_vreinterpret_v_i64m1_u64m1(mag_i64);

                    vint32mf2_t digits = __riscv_vmv_v_x_i32mf2(1, vl);
                    const vint32mf2_t vzero = __riscv_vmv_v_x_i32mf2(0, vl);
                    const vint32mf2_t vone = __riscv_vmv_v_x_i32mf2(1, vl);
                    vbool64_t m;
                    vint32mf2_t inc;

                    m = __riscv_vmsgeu_vx_u64m1_b64(mag, 10ULL, vl);
                    inc = __riscv_vmerge_vvm_i32mf2(vzero, vone, m, vl);
                    digits = __riscv_vadd_vv_i32mf2(digits, inc, vl);
                    m = __riscv_vmsgeu_vx_u64m1_b64(mag, 100ULL, vl);
                    inc = __riscv_vmerge_vvm_i32mf2(vzero, vone, m, vl);
                    digits = __riscv_vadd_vv_i32mf2(digits, inc, vl);
                    m = __riscv_vmsgeu_vx_u64m1_b64(mag, 1000ULL, vl);
                    inc = __riscv_vmerge_vvm_i32mf2(vzero, vone, m, vl);
                    digits = __riscv_vadd_vv_i32mf2(digits, inc, vl);
                    m = __riscv_vmsgeu_vx_u64m1_b64(mag, 10000ULL, vl);
                    inc = __riscv_vmerge_vvm_i32mf2(vzero, vone, m, vl);
                    digits = __riscv_vadd_vv_i32mf2(digits, inc, vl);
                    m = __riscv_vmsgeu_vx_u64m1_b64(mag, 100000ULL, vl);
                    inc = __riscv_vmerge_vvm_i32mf2(vzero, vone, m, vl);
                    digits = __riscv_vadd_vv_i32mf2(digits, inc, vl);
                    m = __riscv_vmsgeu_vx_u64m1_b64(mag, 1000000ULL, vl);
                    inc = __riscv_vmerge_vvm_i32mf2(vzero, vone, m, vl);
                    digits = __riscv_vadd_vv_i32mf2(digits, inc, vl);
                    m = __riscv_vmsgeu_vx_u64m1_b64(mag, 10000000ULL, vl);
                    inc = __riscv_vmerge_vvm_i32mf2(vzero, vone, m, vl);
                    digits = __riscv_vadd_vv_i32mf2(digits, inc, vl);
                    m = __riscv_vmsgeu_vx_u64m1_b64(mag, 100000000ULL, vl);
                    inc = __riscv_vmerge_vvm_i32mf2(vzero, vone, m, vl);
                    digits = __riscv_vadd_vv_i32mf2(digits, inc, vl);
                    m = __riscv_vmsgeu_vx_u64m1_b64(mag, 1000000000ULL, vl);
                    inc = __riscv_vmerge_vvm_i32mf2(vzero, vone, m, vl);
                    digits = __riscv_vadd_vv_i32mf2(digits, inc, vl);
                    m = __riscv_vmsgeu_vx_u64m1_b64(mag, 10000000000ULL, vl);
                    inc = __riscv_vmerge_vvm_i32mf2(vzero, vone, m, vl);
                    digits = __riscv_vadd_vv_i32mf2(digits, inc, vl);
                    m = __riscv_vmsgeu_vx_u64m1_b64(mag, 100000000000ULL, vl);
                    inc = __riscv_vmerge_vvm_i32mf2(vzero, vone, m, vl);
                    digits = __riscv_vadd_vv_i32mf2(digits, inc, vl);
                    m = __riscv_vmsgeu_vx_u64m1_b64(mag, 1000000000000ULL, vl);
                    inc = __riscv_vmerge_vvm_i32mf2(vzero, vone, m, vl);
                    digits = __riscv_vadd_vv_i32mf2(digits, inc, vl);
                    m = __riscv_vmsgeu_vx_u64m1_b64(mag, 10000000000000ULL, vl);
                    inc = __riscv_vmerge_vvm_i32mf2(vzero, vone, m, vl);
                    digits = __riscv_vadd_vv_i32mf2(digits, inc, vl);
                    m = __riscv_vmsgeu_vx_u64m1_b64(mag, 100000000000000ULL, vl);
                    inc = __riscv_vmerge_vvm_i32mf2(vzero, vone, m, vl);
                    digits = __riscv_vadd_vv_i32mf2(digits, inc, vl);
                    m = __riscv_vmsgeu_vx_u64m1_b64(mag, 1000000000000000ULL, vl);
                    inc = __riscv_vmerge_vvm_i32mf2(vzero, vone, m, vl);
                    digits = __riscv_vadd_vv_i32mf2(digits, inc, vl);
                    m = __riscv_vmsgeu_vx_u64m1_b64(mag, 10000000000000000ULL, vl);
                    inc = __riscv_vmerge_vvm_i32mf2(vzero, vone, m, vl);
                    digits = __riscv_vadd_vv_i32mf2(digits, inc, vl);
                    m = __riscv_vmsgeu_vx_u64m1_b64(mag, 100000000000000000ULL, vl);
                    inc = __riscv_vmerge_vvm_i32mf2(vzero, vone, m, vl);
                    digits = __riscv_vadd_vv_i32mf2(digits, inc, vl);
                    m = __riscv_vmsgeu_vx_u64m1_b64(mag, 1000000000000000000ULL, vl);
                    inc = __riscv_vmerge_vvm_i32mf2(vzero, vone, m, vl);
                    digits = __riscv_vadd_vv_i32mf2(digits, inc, vl);
                    m = __riscv_vmsgeu_vx_u64m1_b64(mag, 10000000000000000000ULL, vl);
                    inc = __riscv_vmerge_vvm_i32mf2(vzero, vone, m, vl);
                    digits = __riscv_vadd_vv_i32mf2(digits, inc, vl);

                    vacc = __riscv_vadd_vv_i32mf2(vacc, digits, vl);
                }
            }

            __riscv_vse32_v_i32mf2((int32_t *)&digit_sum[r][c], vacc, vl);

            c += (int)vl;
        }
    }
}
