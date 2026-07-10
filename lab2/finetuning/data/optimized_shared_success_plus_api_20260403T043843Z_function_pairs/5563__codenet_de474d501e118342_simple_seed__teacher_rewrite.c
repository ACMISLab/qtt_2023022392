/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5563
 * Dataset record id: teacher::codenet_de474d501e118342_simple_seed::grounded_direct_v1
 * sample_id: codenet_de474d501e118342_simple_seed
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
int find_start_and_reset(const char *a, int *d, int *used, int m, int n) {
    int total = m * n;
    int start = -1;
    for (int idx = 0; idx < total; ++idx) {
        d[idx] = -1;
        used[idx] = 0;
        if (start == -1 && a[idx] == 'S') {
            start = idx;
        }
    }
    return start;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_start_and_reset(const char *a, int *d, int *used, int m, int n)
{
    int total = m * n;
    if (total <= 0) {
        return -1;
    }

    const uint32_t sentinel = ~(uint32_t)0;
    size_t remaining = (size_t)total;

    size_t vlmax = __riscv_vsetvl_e32m4(remaining);
    vuint32m4_t minv = __riscv_vmv_v_x_u32m4(sentinel, vlmax);

    vint32m4_t vneg1 = __riscv_vmv_v_x_i32m4(-1, vlmax);
    vint32m4_t vzero32 = __riscv_vmv_v_x_i32m4(0, vlmax);

    size_t idx = 0;
    while (remaining) {
        size_t vl = __riscv_vsetvl_e32m4(remaining);

        __riscv_vse32_v_i32m4((int32_t *)d + idx, vneg1, vl);
        __riscv_vse32_v_i32m4((int32_t *)used + idx, vzero32, vl);

        vuint8m1_t va = __riscv_vle8_v_u8m1((const uint8_t *)a + idx, vl);
        vbool8_t match = __riscv_vmseq_vx_u8m1_b8(va, (uint8_t)'S', vl);

        vuint32m4_t vid = __riscv_vid_v_u32m4(vl);
        vuint32m4_t idxv = __riscv_vadd_vx_u32m4(vid, (uint32_t)idx, vl);
        vuint32m4_t vsentinel = __riscv_vmv_v_x_u32m4(sentinel, vl);
        vuint32m4_t cand = __riscv_vmerge_vvm_u32m4(vsentinel, idxv, match, vl);
        minv = __riscv_vminu_vv_u32m4(minv, cand, vl);

        idx += vl;
        remaining -= vl;
    }

    vuint32m1_t red = __riscv_vredminu_vs_u32m4_u32m1(
        minv, __riscv_vmv_v_x_u32m1(sentinel, vlmax), vlmax);
    uint32_t min_idx = __riscv_vmv_x_s_u32m1_u32(red);

    return (min_idx == sentinel) ? -1 : (int)min_idx;
}
