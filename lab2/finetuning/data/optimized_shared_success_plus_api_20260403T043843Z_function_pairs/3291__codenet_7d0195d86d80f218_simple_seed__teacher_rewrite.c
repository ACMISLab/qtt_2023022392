/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3291
 * Dataset record id: teacher::codenet_7d0195d86d80f218_simple_seed::grounded_direct_v1
 * sample_id: codenet_7d0195d86d80f218_simple_seed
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
int simple_seed_update(int *data, int *x, int a0, int L) {
    int c = 0;
    for (int j = 0; j < L; ++j) {
        int idx = a0 + j;
        int v = data[idx];
        x[j] = idx % 10;
        c += (v == -1);
        data[idx] = (v == -1) ? j : v;
    }
    return c;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_update(int *data, int *x, int a0, int L)
{
    if (L <= 0) return 0;

    int j = 0;
    int *data_base = data + a0;

    size_t vlmax = __riscv_vsetvl_e32m1(~(size_t)0);
    vuint32m1_t vcount = __riscv_vmv_v_x_u32m1(0, vlmax);

    int vlmax_i = (int)vlmax;
    for (; j + vlmax_i <= L; j += vlmax_i) {
        size_t vl = vlmax;

        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(data_base + j), vl);
        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, -1, vl);

        vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vl);
        vuint32m1_t vone = __riscv_vmv_v_x_u32m1(1, vl);
        vuint32m1_t vinc = __riscv_vmerge_vvm_u32m1(vzero, vone, m, vl);
        vcount = __riscv_vadd_vv_u32m1(vcount, vinc, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t j_u32 = __riscv_vadd_vx_u32m1(vid, (uint32_t)j, vl);
        vint32m1_t j_i32 = __riscv_vreinterpret_v_u32m1_i32m1(j_u32);

        vint32m1_t updated = __riscv_vmerge_vvm_i32m1(v, j_i32, m, vl);
        __riscv_vse32_v_i32m1((int32_t *)(data_base + j), updated, vl);

        vint32m1_t idx = __riscv_vadd_vx_i32m1(j_i32, (int32_t)a0, vl);
        vint32m1_t xvec = __riscv_vrem_vx_i32m1(idx, 10, vl);
        __riscv_vse32_v_i32m1((int32_t *)(x + j), xvec, vl);
    }

    vuint32m1_t vcount0 = __riscv_vmv_v_x_u32m1(0, vlmax);
    vuint32m1_t vred = __riscv_vredsum_vs_u32m1_u32m1(vcount, vcount0, vlmax);
    uint32_t c = 0;
    __riscv_vse32_v_u32m1(&c, vred, 1);

    for (; j < L; ++j) {
        int idx = a0 + j;
        int v = data_base[j];
        x[j] = idx % 10;
        c += (v == -1);
        data_base[j] = (v == -1) ? j : v;
    }

    return c;
}
