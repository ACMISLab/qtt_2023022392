/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3271
 * Dataset record id: teacher::codenet_7bea542e8a653e98_variant_a::grounded_direct_v1
 * sample_id: codenet_7bea542e8a653e98_variant_a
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
int sieve_stride_reduce(int n, int step, int *pn, const int *data) {
    if (n <= 0 || pn == 0 || data == 0) {
        return 0;
    }
    if (step <= 0) {
        step = 1;
    }

    for (int i = 0; i < n; ++i) {
        pn[i] = 1;
    }
    pn[0] = 0;
    if (n > 1) {
        pn[1] = 0;
    }

    for (int p = 2; p <= n / p; ++p) {
        if (pn[p] == 0) {
            continue;
        }
        for (int j = p * p; j < n; j += p) {
            pn[j] = 0;
        }
    }

    int acc = 0;
    for (int i = 0; i < n; i += step) {
        int v = *(data + i);
        if (pn[i]) {
            acc += v;
        } else if ((i & 1) == 0) {
            acc -= v;
        }
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_stride_reduce(int n, int step, int *pn, const int *data)
{
    if (n <= 0 || pn == 0 || data == 0) {
        return 0;
    }
    if (step <= 0) {
        step = 1;
    }

    int init_i = 0;
    while (init_i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - init_i));
        vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1(pn + init_i, ones, vl);
        init_i += (int)vl;
    }

    pn[0] = 0;
    if (n > 1) {
        pn[1] = 0;
    }

    for (int p = 2; p <= n / p; ++p) {
        if (pn[p] == 0) {
            continue;
        }
        for (int j = p * p; j < n; j += p) {
            pn[j] = 0;
        }
    }

    int count = (n + step - 1) / step;
    ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    int vlmax_i = (int)vlmax;

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vuint32m1_t vpar = __riscv_vand_vx_u32m1(vid, 1u, vlmax);
    vbool32_t meven_lane = __riscv_vmseq_vx_u32m1_b32(vpar, 0u, vlmax);
    vbool32_t modd_lane = __riscv_vmseq_vx_u32m1_b32(vpar, 1u, vlmax);

    int t = 0;
    if ((step & 1) == 0) {
        for (; t + vlmax_i <= count; t += vlmax_i) {
            const int32_t *pdata = (const int32_t *)(const void *)(data + (ptrdiff_t)t * (ptrdiff_t)step);
            const int32_t *pmark = (const int32_t *)(const void *)(pn + (ptrdiff_t)t * (ptrdiff_t)step);

            vint32m1_t vdata = __riscv_vlse32_v_i32m1(pdata, byte_stride, vlmax);
            vint32m1_t vmark = __riscv_vlse32_v_i32m1(pmark, byte_stride, vlmax);

            vbool32_t mprime = __riscv_vmsne_vx_i32m1_b32(vmark, 0, vlmax);
            vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, vdata, vlmax);
            vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vneg, vdata, mprime, vlmax);

            vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vlmax);
        }
    } else {
        for (; t + vlmax_i <= count; t += vlmax_i) {
            const int32_t *pdata = (const int32_t *)(const void *)(data + (ptrdiff_t)t * (ptrdiff_t)step);
            const int32_t *pmark = (const int32_t *)(const void *)(pn + (ptrdiff_t)t * (ptrdiff_t)step);

            vint32m1_t vdata = __riscv_vlse32_v_i32m1(pdata, byte_stride, vlmax);
            vint32m1_t vmark = __riscv_vlse32_v_i32m1(pmark, byte_stride, vlmax);

            vbool32_t mprime = __riscv_vmsne_vx_i32m1_b32(vmark, 0, vlmax);
            vbool32_t meven = (t & 1) ? modd_lane : meven_lane;

            vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, vdata, vlmax);
            vint32m1_t vtmp = __riscv_vmerge_vvm_i32m1(vzero, vneg, meven, vlmax);
            vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vtmp, vdata, mprime, vlmax);

            vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vlmax);
        }
    }

    int acc = 0;
    {
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        int32_t sum = 0;
        __riscv_vse32_v_i32m1(&sum, vred, 1);
        acc = (int)sum;
    }

    for (; t < count; ++t) {
        int idx = t * step;
        int v = data[idx];
        if (pn[idx]) {
            acc += v;
        } else if ((idx & 1) == 0) {
            acc -= v;
        }
    }

    return acc;
}
