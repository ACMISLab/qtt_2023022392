/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4545
 * Dataset record id: teacher::codenet_afcd560031955afc_simple_seed::grounded_direct_v1
 * sample_id: codenet_afcd560031955afc_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int remove_all_ts(int h, int w, const unsigned char *restrict can_remove_map, unsigned char *restrict ts) {
    int removed = 0;
    int n = h * w;
    for (int i = 0; i < n; ++i) {
        unsigned char can = (unsigned char)(can_remove_map[i] != 0);
        ts[i] = can ? 0u : ts[i];
        removed |= (int)can;
    }
    return removed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int remove_all_ts(int h, int w, const unsigned char *restrict can_remove_map,
                  unsigned char *restrict ts)
{
    int removed = 0;
    int n = h * w;
    if (n <= 0) {
        return 0;
    }

    size_t nn = (size_t)n;
    size_t vlmax = __riscv_vsetvl_e8m1(nn);

    vuint8m1_t vor_acc = __riscv_vmv_v_x_u8m1(0, vlmax);

    size_t i = 0;
    while (i + vlmax <= nn) {
        vuint8m1_t vmap = __riscv_vle8_v_u8m1(can_remove_map + i, vlmax);
        vor_acc = __riscv_vor_vv_u8m1(vor_acc, vmap, vlmax);

        vbool8_t mremove = __riscv_vmsne_vx_u8m1_b8(vmap, 0, vlmax);
        vuint8m1_t vts = __riscv_vle8_v_u8m1(ts + i, vlmax);
        vts = __riscv_vmerge_vxm_u8m1(vts, 0, mremove, vlmax);
        __riscv_vse8_v_u8m1(ts + i, vts, vlmax);

        i += vlmax;
    }

    for (; i < nn; ++i) {
        unsigned char can = (unsigned char)(can_remove_map[i] != 0);
        if (can) {
            ts[i] = 0;
        }
        removed |= (int)can;
    }

    vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0, vlmax);
    vuint8m1_t vred = __riscv_vredmaxu_vs_u8m1_u8m1(vor_acc, vzero, vlmax);
    unsigned char any = 0;
    __riscv_vse8_v_u8m1(&any, vred, 1);
    removed |= (any != 0);

    return removed;
}
