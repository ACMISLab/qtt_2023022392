/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5821
 * Dataset record id: teacher::codenet_f3bbd579f0678218_simple_seed::grounded_direct_v1
 * sample_id: codenet_f3bbd579f0678218_simple_seed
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
void select_min_distance_towns(int townnum, int start, int *dis, int *used) {
    int town;
    dis[start] = 0;
    while (1) {
        town = -1;
        for (int i = 0; i < townnum; i++) {
            if (!used[i] && (town == -1 || dis[town] > dis[i])) {
                town = i;
            }
        }
        if (town == -1) {
            break;
        }
        used[town] = 1;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void select_min_distance_towns(int townnum, int start, int *dis, int *used)
{
    dis[start] = 0;

    if (townnum <= 0) {
        return;
    }

    for (int i = 0; i < townnum; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(townnum - i));
        vint32m1_t vused = __riscv_vle32_v_i32m1((const int32_t *)(used + i), vl);

        vbool32_t m0 = __riscv_vmseq_vx_i32m1_b32(vused, 0, vl);
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        vused = __riscv_vmerge_vvm_i32m1(vused, vone, m0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(used + i), vused, vl);

        i += (int)vl;
    }
}
