/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4430
 * Dataset record id: teacher::codenet_ab78e1a69331a4fb_simple_seed::grounded_direct_v1
 * sample_id: codenet_ab78e1a69331a4fb_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_fp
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
void shell_gap_insert_double(double *restrict a, int n, int g, long long *restrict cnt)
{
    int j;
    double v;
    double pow(double, double);

    if (!a || !cnt || n <= 0 || g <= 0 || g >= n) return;

    const long long limit = (long long)pow((double)n, 1.5);

    for (int i = g; i < n; ++i) {
        v = a[i];
        j = i - g;
        while (j >= 0 && a[j] > v) {
            a[j + g] = a[j];
            j -= g;
            (*cnt)++;
            if (*cnt > limit) return;
        }
        a[j + g] = v;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void shell_gap_insert_double(double *restrict a, int n, int g, long long *restrict cnt)
{
    int j;
    double v;
    double pow(double, double);

    if (!a || !cnt || n <= 0 || g <= 0 || g >= n) return;

    const long long limit = (long long)pow((double)n, 1.5);

    for (int i = g; i < n; ++i) {
        v = a[i];

        int scan = i - g;
        while (scan >= 0 && a[scan] > v) {
            scan -= g;
        }
        int insert_pos = scan + g;

        int full_shifts = (i - insert_pos) / g;
        if (full_shifts <= 0) {
            a[insert_pos] = v;
            continue;
        }

        long long c = *cnt;

        if (c + (long long)full_shifts <= limit) {
            if (g == 1) {
                int k = i - 1;
                int remaining = full_shifts;
                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)remaining);
                    int start = k - (int)vl + 1;
                    vfloat64m1_t vsrc = __riscv_vle64_v_f64m1((const double *)(a + start), vl);
                    __riscv_vse64_v_f64m1(a + start + 1, vsrc, vl);
                    k -= (int)vl;
                    remaining -= (int)vl;
                }
            } else {
                ptrdiff_t stride = (ptrdiff_t)g * (ptrdiff_t)sizeof(double);
                int t_end = full_shifts - 1;
                int remaining = full_shifts;
                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)remaining);
                    int t0 = t_end - (int)vl + 1;
                    const double *src = a + insert_pos + t0 * g;
                    double *dst = a + insert_pos + (t0 + 1) * g;
                    vfloat64m1_t vsrc = __riscv_vlse64_v_f64m1(src, stride, vl);
                    __riscv_vsse64_v_f64m1(dst, stride, vsrc, vl);
                    t_end -= (int)vl;
                    remaining -= (int)vl;
                }
            }

            c += (long long)full_shifts;
            *cnt = c;
            a[insert_pos] = v;
        } else {
            long long shifts_to_do_ll = (c > limit) ? 1 : (limit - c + 1);
            if (shifts_to_do_ll < 1) shifts_to_do_ll = 1;
            if (shifts_to_do_ll > (long long)full_shifts) shifts_to_do_ll = (long long)full_shifts;
            int shifts_to_do = (int)shifts_to_do_ll;

            if (g == 1) {
                int k = i - 1;
                int remaining = shifts_to_do;
                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)remaining);
                    int start = k - (int)vl + 1;
                    vfloat64m1_t vsrc = __riscv_vle64_v_f64m1((const double *)(a + start), vl);
                    __riscv_vse64_v_f64m1(a + start + 1, vsrc, vl);
                    k -= (int)vl;
                    remaining -= (int)vl;
                }
            } else {
                ptrdiff_t stride = (ptrdiff_t)g * (ptrdiff_t)sizeof(double);
                int block_start = i - shifts_to_do * g;
                int t_end = shifts_to_do - 1;
                int remaining = shifts_to_do;
                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)remaining);
                    int t0 = t_end - (int)vl + 1;
                    const double *src = a + block_start + t0 * g;
                    double *dst = a + block_start + (t0 + 1) * g;
                    vfloat64m1_t vsrc = __riscv_vlse64_v_f64m1(src, stride, vl);
                    __riscv_vsse64_v_f64m1(dst, stride, vsrc, vl);
                    t_end -= (int)vl;
                    remaining -= (int)vl;
                }
            }

            c += (long long)shifts_to_do;
            *cnt = c;
            return;
        }
    }
}
