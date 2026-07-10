/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5976
 * Dataset record id: teacher::codenet_0b9871c3a1b9f2ba_simple_seed::whitelist_strict_v1
 * sample_id: codenet_0b9871c3a1b9f2ba_simple_seed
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
void update(int now, double t, double v, double *restrict lim) {
    now *= 2;
    t *= 2;
    const double end = (double)now + t;
    for (int i = now; (double)i <= end; ++i) {
        const double cur = lim[i];
        lim[i] = (cur < v) ? cur : v;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update(int now, double t, double v, double *restrict lim)
{
    now *= 2;
    t *= 2;
    const double end = (double)now + t;

    if (v != v) {
        for (int i = now; (double)i <= end; ++i) {
            lim[i] = v;
        }
        return;
    }

    long long i_end = (long long)end;
    if ((double)i_end > end) {
        --i_end;
    }
    if (i_end < (long long)now) {
        return;
    }

    size_t n = (size_t)(i_end - (long long)now + 1);
    double *base = lim + now;

    for (size_t off = 0; off < n; ) {
        size_t vl = __riscv_vsetvl_e64m1(n - off);
        vfloat64m1_t vcur = __riscv_vle64_v_f64m1(base + off, vl);
        vbool64_t m = __riscv_vmflt_vf_f64m1_b64(vcur, v, vl);
        vfloat64m1_t vv = __riscv_vfmv_v_f_f64m1(v, vl);
        vfloat64m1_t vout = __riscv_vmerge_vvm_f64m1(vv, vcur, m, vl);
        __riscv_vse64_v_f64m1(base + off, vout, vl);
        off += vl;
    }
}
