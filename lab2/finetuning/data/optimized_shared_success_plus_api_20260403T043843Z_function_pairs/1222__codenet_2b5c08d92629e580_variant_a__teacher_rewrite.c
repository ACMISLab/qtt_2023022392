/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1222
 * Dataset record id: teacher::codenet_2b5c08d92629e580_variant_a::grounded_direct_v1
 * sample_id: codenet_2b5c08d92629e580_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_int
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
long long accumulate_strided_deltas(const int *data, int n, int origin, int max_step, int threshold, long long *per_step) {
    if (data == 0 || per_step == 0 || n <= 1) {
        return 0;
    }

    if (origin < 0) {
        origin = 0;
    }
    if (max_step > 9) {
        max_step = 9;
    }
    if (max_step >= n) {
        max_step = n - 1;
    }
    if (origin >= max_step) {
        return 0;
    }

    long long ans = 0;
    int out_idx = 0;

    for (int step = origin + 1; step <= max_step; ++step) {
        long long partial = 0;
        for (int idx = step; idx < n; idx += step) {
            int delta = *(data + idx) - *(data + idx - step);
            if (delta > threshold) {
                partial += delta;
            } else if (delta < -threshold) {
                partial -= delta;
            } else {
                partial += delta / 2;
            }
        }
        per_step[out_idx++] = partial;
        ans += partial;
    }

    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long accumulate_strided_deltas(const int *data, int n, int origin, int max_step, int threshold, long long *per_step)
{
    if (data == 0 || per_step == 0 || n <= 1) {
        return 0;
    }

    if (origin < 0) {
        origin = 0;
    }
    if (max_step > 9) {
        max_step = 9;
    }
    if (max_step >= n) {
        max_step = n - 1;
    }
    if (origin >= max_step) {
        return 0;
    }

    long long ans = 0;
    int out_idx = 0;

    for (int step = origin + 1; step <= max_step; ++step) {
        int count = (n - 1) / step;
        size_t vl_acc = __riscv_vsetvl_e64m1((size_t)count);
        vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vl_acc);

        long long thr = (long long)threshold;
        long long neg_thr = -thr;
        ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);

        int idx = step;
        while (idx < n) {
            int remaining = ((n - 1 - idx) / step) + 1;
            size_t vl = __riscv_vsetvl_e64m1((size_t)remaining);

            vint32mf2_t vcur32 = __riscv_vlse32_v_i32mf2(data + idx, byte_stride, vl);
            vint32mf2_t vprev32 = __riscv_vlse32_v_i32mf2(data + idx - step, byte_stride, vl);

            vint64m1_t vdelta = __riscv_vwsub_vv_i64m1(vcur32, vprev32, vl);

            vbool64_t m_pos = __riscv_vmsgt_vx_i64m1_b64(vdelta, (long)thr, vl);
            vbool64_t m_neg = __riscv_vmslt_vx_i64m1_b64(vdelta, (long)neg_thr, vl);

            vint64m1_t q = __riscv_vsra_vx_i64m1(vdelta, 1, vl);
            vint64m1_t lsb = __riscv_vand_vx_i64m1(vdelta, 1, vl);
            vbool64_t odd = __riscv_vmsne_vx_i64m1_b64(lsb, 0, vl);
            vbool64_t neg = __riscv_vmslt_vx_i64m1_b64(vdelta, 0, vl);
            vbool64_t corr_m = __riscv_vmand_mm_b64(neg, odd, vl);

            vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl);
            vint64m1_t vone = __riscv_vmv_v_x_i64m1(1, vl);
            vint64m1_t corr = __riscv_vmerge_vvm_i64m1(vzero, vone, corr_m, vl);
            q = __riscv_vadd_vv_i64m1(q, corr, vl);

            vint64m1_t negdelta = __riscv_vsub_vv_i64m1(vzero, vdelta, vl);

            vint64m1_t vcontrib = q;
            vcontrib = __riscv_vmerge_vvm_i64m1(vcontrib, negdelta, m_neg, vl);
            vcontrib = __riscv_vmerge_vvm_i64m1(vcontrib, vdelta, m_pos, vl);

            vacc = __riscv_vadd_vv_i64m1(vacc, vcontrib, vl);
            idx += step * (int)vl;
        }

        long red_buf[1];
        vint64m1_t vinit = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vacc, vinit, vl_acc);
        __riscv_vse64_v_i64m1(red_buf, vred, 1);

        long long partial = (long long)red_buf[0];
        per_step[out_idx++] = partial;
        ans += partial;
    }

    return ans;
}
