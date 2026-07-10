/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4528
 * Dataset record id: teacher::codenet_aef24eb818c1c4e5_simple_seed::grounded_direct_v1
 * sample_id: codenet_aef24eb818c1c4e5_simple_seed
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
int codenet_simple_seed_fp_v1(long long n, int out_cap, float *restrict out_ratio, long long *restrict out_v) {
    long long dig = 0;
    long long pow10 = 1;
    int stored = 0;

    if (n < 1 || out_cap <= 0) return 0;

    while (pow10 <= n) {
        if (pow10 > 922337203685477580LL) break; /* avoid signed overflow on *10 */
        long long pow10_next = pow10 * 10;

        long long base = n - (n % pow10_next);

        for (int i = 0; i < 9; ++i) {
            long long v = base + (long long)i * pow10 - 1;

            if (v >= n) {
                long long t = v;
                long long sum = 0;
                while (t > 0) {
                    sum += (t % 10);
                    t /= 10;
                }

                double ratio = (double)v / (sum ? (double)sum : 0.0);

                if (stored < out_cap) {
                    out_ratio[stored] = (float)ratio;
                    out_v[stored] = v;
                    ++stored;
                }
            }
        }

        ++dig;
        pow10 = pow10_next;
    }

    --dig;
    return stored;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int codenet_simple_seed_fp_v1(long long n, int out_cap, float *restrict out_ratio, long long *restrict out_v)
{
    long long dig = 0;
    long long pow10 = 1;
    int stored = 0;

    if (n < 1 || out_cap <= 0) return 0;

    while (pow10 <= n && stored < out_cap) {
        if (pow10 > 922337203685477580LL) break;
        long long pow10_next = pow10 * 10;

        long long base = n - (n % pow10_next);

        long long rem = n - base;
        int start = (int)(rem / pow10) + 1;
        int count = 9 - start;
        if (count > 0) {
            int remaining = out_cap - stored;
            int proc = (count < remaining) ? count : remaining;

            long long base_start = base + (long long)start * pow10 - 1;
            int done = 0;
            while (done < proc) {
                size_t vl = __riscv_vsetvl_e64m2((size_t)(proc - done));

                vuint64m2_t vid = __riscv_vid_v_u64m2(vl);
                vuint64m2_t voff = __riscv_vadd_vx_u64m2(vid, (uint64_t)done, vl);
                vint64m2_t ioff = __riscv_vreinterpret_v_u64m2_i64m2(voff);

                vint64m2_t vmul = __riscv_vmul_vx_i64m2(ioff, pow10, vl);
                vint64m2_t v = __riscv_vadd_vx_i64m2(vmul, base_start, vl);

                vint64m2_t t = v;
                vint64m2_t sum = __riscv_vmv_v_x_i64m2(0, vl);
                vbool32_t mask_active = __riscv_vmsgt_vx_i64m2_b32(t, 0, vl);
                while (__riscv_vfirst_m_b32(mask_active, vl) >= 0) {
                    vint64m2_t rem10 = __riscv_vrem_vx_i64m2(t, 10, vl);
                    sum = __riscv_vadd_vv_i64m2_m(mask_active, sum, rem10, vl);
                    t = __riscv_vdiv_vx_i64m2(t, 10, vl);
                    mask_active = __riscv_vmsgt_vx_i64m2_b32(t, 0, vl);
                }

                vfloat64m2_t vf = __riscv_vfcvt_f_x_v_f64m2(v, vl);
                vfloat64m2_t sf = __riscv_vfcvt_f_x_v_f64m2(sum, vl);
                vfloat64m2_t rd = __riscv_vfdiv_vv_f64m2(vf, sf, vl);
                vfloat32m1_t rf = __riscv_vfncvt_f_f_w_f32m1(rd, vl);

                __riscv_vse64_v_i64m2((int64_t *)(out_v + stored + done), v, vl);
                __riscv_vse32_v_f32m1(out_ratio + stored + done, rf, vl);
                done += (int)vl;
            }

            stored += proc;
        }

        ++dig;
        pow10 = pow10_next;
    }

    --dig;
    return stored;
}
