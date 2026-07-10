/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5763
 * Dataset record id: teacher::codenet_edc35169728ba3b6_simple_seed::grounded_direct_v1
 * sample_id: codenet_edc35169728ba3b6_simple_seed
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
int init_vis_and_push_start(int *vis, int total, int s, int *queue)
{
    for (int i = 0; i < total; i++) {
        vis[i] = -1;
    }
    queue[0] = s;
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int init_vis_and_push_start(int *vis, int total, int s, int *queue)
{
    if (total > 0) {
        size_t vlmax = __riscv_vsetvlmax_e32m1();
        vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vlmax);
        int i = 0;
        while (i < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
            __riscv_vse32_v_i32m1((int32_t *)(vis + i), vneg1, vl);
            i += (int)vl;
        }
    }
    queue[0] = s;
    return 1;
}
