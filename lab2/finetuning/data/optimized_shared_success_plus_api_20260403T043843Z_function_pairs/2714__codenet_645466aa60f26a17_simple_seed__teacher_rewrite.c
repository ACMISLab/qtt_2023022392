/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2714
 * Dataset record id: teacher::codenet_645466aa60f26a17_simple_seed::grounded_direct_v1
 * sample_id: codenet_645466aa60f26a17_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
double topk_mean_and_distinct_copy(const double *v, int n, int a, double *out, int *cnt_out) {
    int limit = (a < n) ? a : n;
    if (limit <= 0) {
        *cnt_out = 0;
        return 0.0;
    }
    double sum = v[0];
    double prev = v[0];
    out[0] = prev;
    int distinct = 1;
    for (int i = 1; i < limit; ++i) {
        double x = v[i];
        out[i] = x;
        sum += x;
        distinct += (x != prev);
        prev = x;
    }
    *cnt_out = distinct;
    return sum / (double)limit;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double topk_mean_and_distinct_copy(const double *v, int n, int a, double *out, int *cnt_out)
{
    int limit = (a < n) ? a : n;
    if (limit <= 0) {
        *cnt_out = 0;
        return 0.0;
    }

    double first = v[0];
    out[0] = first;

    if (limit == 1) {
        *cnt_out = 1;
        return first;
    }

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)(limit - 1));
    vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vuint64m1_t vtrans = __riscv_vmv_v_x_u64m1(0, vlmax);

    for (int i = 1; i < limit; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(limit - i));

        vfloat64m1_t vx = __riscv_vle64_v_f64m1(v + i, vl);
        __riscv_vse64_v_f64m1(out + i, vx, vl);

        vsum = __riscv_vfadd_vv_f64m1_tu(vsum, vsum, vx, vl);

        vfloat64m1_t vprev = __riscv_vle64_v_f64m1(v + i - 1, vl);
        vbool64_t m_ne = __riscv_vmfne_vv_f64m1_b64(vx, vprev, vl);
        vtrans = __riscv_vadd_vx_u64m1_m(m_ne, vtrans, 1, vl);

        i += (int)vl;
    }

    __riscv_vsetvl_e64m1(vlmax);

    vfloat64m1_t vzero_f = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vred_f = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero_f, vlmax);
    double sum = first + __riscv_vfmv_f_s_f64m1_f64(vred_f);

    vuint64m1_t vzero_u = __riscv_vmv_v_x_u64m1(0, vlmax);
    vuint64m1_t vred_u = __riscv_vredsum_vs_u64m1_u64m1(vtrans, vzero_u, vlmax);
    uint64_t transitions = __riscv_vmv_x_s_u64m1_u64(vred_u);

    int distinct = 1 + (int)transitions;
    *cnt_out = distinct;
    return sum / (double)limit;
}
