/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4482
 * Dataset record id: teacher::codenet_acd850f0084f704d_variant_a::grounded_direct_v1
 * sample_id: codenet_acd850f0084f704d_variant_a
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
int accumulate_strided_hits(int n, const int *steps, const int *weights, int rule_count, int limit, int *score) {
    for (int i = 0; i < n; ++i) {
        score[i] = 0;
    }

    for (int r = 0; r < rule_count; ++r) {
        int step = steps[r];
        if (step <= 0) {
            continue;
        }
        int start = r % step;
        for (int idx = start; idx < n; idx += step) {
            *(score + idx) += weights[r];
        }
    }

    int total = 0;
    for (int i = 0; i < n; ++i) {
        if (score[i] >= limit) {
            total += score[i];
        } else if (i > 0 && (i % 3 == 0)) {
            score[i] = (score[i] + score[i - 1]) / 2;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_strided_hits(int n, const int *steps, const int *weights, int rule_count, int limit, int *score)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(score + i), vz, vl);
        i += (int)vl;
    }

    for (int r = 0; r < rule_count; ++r) {
        int step = steps[r];
        if (step <= 0) {
            continue;
        }

        int start = r % step;
        if (start >= n) {
            continue;
        }

        int count = (n - 1 - start) / step + 1;
        ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);
        int processed = 0;
        int w = weights[r];

        while (processed < count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - processed));
            int *base = score + start + processed * step;
            vint32m1_t vs = __riscv_vlse32_v_i32m1((const int32_t *)base, byte_stride, vl);
            vint32m1_t vo = __riscv_vadd_vx_i32m1(vs, w, vl);
            __riscv_vsse32_v_i32m1((int32_t *)base, byte_stride, vo, vl);
            processed += (int)vl;
        }
    }

    size_t vlmax = __riscv_vsetvlmax_e64m2();
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vs = __riscv_vle32_v_i32m1((const int32_t *)(score + i), vl);
        vbool32_t ge = __riscv_vmsge_vx_i32m1_b32(vs, limit, vl);
        vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vsel32 = __riscv_vmerge_vvm_i32m1(vzero32, vs, ge, vl);
        vint64m2_t vsel64 = __riscv_vwadd_vx_i64m2(vsel32, 0, vl);
        vsum = __riscv_vadd_vv_i64m2_tu(vsum, vsum, vsel64, vl);
        i += (int)vl;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero, vlmax);
    int64_t total_buf[1];
    __riscv_vse64_v_i64m1(total_buf, vred, 1);
    int total = (int)total_buf[0];

    if (n > 3) {
        int count = (n - 1 - 3) / 3 + 1;
        ptrdiff_t stride_bytes = 3 * (ptrdiff_t)sizeof(int);
        int processed = 0;

        while (processed < count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - processed));
            int *cur = score + 3 + processed * 3;
            int *prev = score + 2 + processed * 3;
            vint32m1_t vcur = __riscv_vlse32_v_i32m1((const int32_t *)cur, stride_bytes, vl);
            vint32m1_t vprev = __riscv_vlse32_v_i32m1((const int32_t *)prev, stride_bytes, vl);

            vbool32_t lt = __riscv_vmslt_vx_i32m1_b32(vcur, limit, vl);
            vint32m1_t vs2 = __riscv_vadd_vv_i32m1(vcur, vprev, vl);
            vint32m1_t vavg = __riscv_vdiv_vx_i32m1(vs2, 2, vl);
            vint32m1_t vnew = __riscv_vmerge_vvm_i32m1(vcur, vavg, lt, vl);
            __riscv_vsse32_v_i32m1((int32_t *)cur, stride_bytes, vnew, vl);

            processed += (int)vl;
        }
    }

    return total;
}
