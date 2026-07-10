/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1001
 * Dataset record id: teacher::codenet_23189355893a2289_simple_seed::grounded_direct_v1
 * sample_id: codenet_23189355893a2289_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int build_min_number_from_digits(int *restrict s, int l)
{
    int i, j;
    int x = 0;

    for (i = 0; i < l; ++i) {
        for (j = i + 1; j < l; ++j) {
            int si = s[i];
            int sj = s[j];
            int do_swap = (si >= sj);
            s[i] = do_swap ? sj : si;
            s[j] = do_swap ? si : sj;
        }
    }

    for (i = 0; i < l; ++i) {
        x = x * 10 + s[i];
    }

    return x;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_min_number_from_digits(int *restrict s, int l)
{
    int i, j;

    if (l <= 0) {
        return 0;
    }

    for (i = 0; i < l; ++i) {
        for (j = i + 1; j < l; ++j) {
            int si = s[i];
            int sj = s[j];
            int do_swap = (si >= sj);
            s[i] = do_swap ? sj : si;
            s[j] = do_swap ? si : sj;
        }
    }

    int64_t digits64[l];
    int64_t weights64[l];
    for (i = 0; i < l; ++i) {
        digits64[i] = (int64_t)s[i];
    }

    unsigned long long w = 1ULL;
    for (i = l - 1; i >= 0; --i) {
        weights64[i] = (int64_t)w;
        w *= 10ULL;
    }

    size_t len = (size_t)l;
    size_t vl = __riscv_vsetvl_e64m1(len);
    size_t limit = len - (len % vl);

    vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vl);
    size_t idx = 0;
    while (idx < limit) {
        vint64m1_t vd = __riscv_vle64_v_i64m1(digits64 + idx, vl);
        vint64m1_t vw = __riscv_vle64_v_i64m1(weights64 + idx, vl);
        vint64m1_t vprod = __riscv_vmul_vv_i64m1(vd, vw, vl);
        vacc = __riscv_vadd_vv_i64m1(vacc, vprod, vl);
        idx += vl;
    }

    int64_t sum = 0;
    vint64m1_t vtmp = vacc;
    for (size_t k = vl; k > 0; --k) {
        sum += __riscv_vmv_x_s_i64m1_i64(vtmp);
        vtmp = __riscv_vslidedown_vx_i64m1(vtmp, 1, k);
    }
    for (; idx < len; ++idx) {
        sum += digits64[idx] * weights64[idx];
    }

    return (int)sum;
}
