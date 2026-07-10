/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4808
 * Dataset record id: teacher::codenet_bb765c9fe02aa612_simple_seed::grounded_direct_v1
 * sample_id: codenet_bb765c9fe02aa612_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: mat2d_int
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
int remove_marked(int *ts, const unsigned char *mark, int H, int W) {
    int removed = 0;
    int n = H * W;
    for (int i = 0; i < n; ++i) {
        int rm = mark[i] != 0;
        int v = ts[i];
        ts[i] = rm ? 0 : v;
        removed |= rm;
    }
    return removed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int remove_marked(int *ts, const unsigned char *mark, int H, int W)
{
    int n = H * W;
    if (n <= 0)
        return 0;

    int removed = 0;
    size_t vl = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vacc = vzero;
    int i = 0;

    while (i + (int)vl <= n) {
        vint32m1_t vts = __riscv_vle32_v_i32m1((const int32_t *)(ts + i), vl);
        vuint8mf4_t vmark = __riscv_vle8_v_u8mf4((const uint8_t *)(mark + i), vl);
        vbool32_t rm = __riscv_vmsne_vx_u8mf4_b32(vmark, (uint8_t)0, vl);

        vint32m1_t vout = __riscv_vmerge_vxm_i32m1(vts, 0, rm, vl);
        __riscv_vse32_v_i32m1((int32_t *)(ts + i), vout, vl);

        vint32m1_t vones = __riscv_vmerge_vxm_i32m1(vzero, 1, rm, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vones, vl);

        i += (int)vl;
    }

    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    int32_t sum0 = 0;
    size_t vl1 = __riscv_vsetvl_e32m1(1);
    __riscv_vse32_v_i32m1(&sum0, vsum, vl1);
    removed = (sum0 != 0);

    for (; i < n; ++i) {
        int rm = mark[i] != 0;
        int v = ts[i];
        ts[i] = rm ? 0 : v;
        removed |= rm;
    }

    return removed;
}
