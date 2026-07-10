/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2894
 * Dataset record id: teacher::codenet_6a924e91982543f7_simple_seed::grounded_direct_v1
 * sample_id: codenet_6a924e91982543f7_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int simple_seed_update(int *arr, int n, int Y) {
    int ret = 0;
    ++Y;
    for (int i = 0; i < n && Y <= 999; ++i, ++Y) {
        int add = 195 + ((Y % 3 == 0) ? 5 : 0);
        int v = arr[i] + add;
        arr[i] = v;
        ret += v;
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_update(int *arr, int n, int Y)
{
    ++Y;

    if (n <= 0 || Y > 999) {
        return 0;
    }

    int max_iters = n;
    int ylimit = 1000 - Y;
    if (ylimit < max_iters) {
        max_iters = ylimit;
    }
    if (max_iters <= 0) {
        return 0;
    }

    int32_t *base = (int32_t *)arr;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)max_iters);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    int ycur = Y;
    while (i < max_iters) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(max_iters - i));

        int r = ycur % 3;
        if (r < 0) r += 3;
        uint32_t offset = (uint32_t)((3 - r) % 3);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vmod = __riscv_vremu_vx_u32m1(vid, (uint32_t)3, vl);
        vbool32_t m0 = __riscv_vmseq_vx_u32m1_b32(vmod, offset, vl);

        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(base + i), vl);
        vint32m1_t vadd = __riscv_vmv_v_x_i32m1(195, vl);
        vadd = __riscv_vmerge_vxm_i32m1(vadd, (int32_t)200, m0, vl);
        vint32m1_t vnew = __riscv_vadd_vv_i32m1(va, vadd, vl);

        __riscv_vse32_v_i32m1(base + i, vnew, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vnew, vl);

        i += (int)vl;
        ycur += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t ret32;
    size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
    __riscv_vse32_v_i32m1(&ret32, vred, vl1);
    return (int)ret32;
}
