/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2184
 * Dataset record id: teacher::codenet_4f628b6eca8dc19f_simple_seed::grounded_direct_v1
 * sample_id: codenet_4f628b6eca8dc19f_simple_seed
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
void ans_make(int max, int box_count, const int *restrict box, int *restrict ans1, int *restrict ans2) {
    ans1[0] = 0;
    ans2[0] = 0;
    for (int i = 1; i <= max; ++i) {
        ans1[i] = i;
        ans2[i] = i;
        for (int j = 1; j <= box_count && i - box[j] >= 0; ++j) {
            int idx = i - box[j];
            int cand1 = ans1[idx] + 1;
            ans1[i] = (cand1 < ans1[i]) ? cand1 : ans1[i];
            int cand2 = ans2[idx] + 1;
            ans2[i] = ((box[j] & 1) && (cand2 < ans2[i])) ? cand2 : ans2[i];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void ans_make(int max, int box_count, const int *restrict box, int *restrict ans1, int *restrict ans2)
{
    ans1[0] = 0;
    ans2[0] = 0;
    if (max >= 1) {
        for (int i = 1; i <= max; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(max - i + 1));
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t v = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
            __riscv_vse32_v_u32m1((uint32_t *)(void *)(ans1 + i), v, vl);
            __riscv_vse32_v_u32m1((uint32_t *)(void *)(ans2 + i), v, vl);
            i += (int)vl;
        }
    }

    int prefix_max = 0;
    for (int j = 1; j <= box_count; ++j) {
        int s = box[j];
        if (s > prefix_max) prefix_max = s;
        if (prefix_max > max) break;

        {
            int i = prefix_max;
            while (i <= max) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(max - i + 1));
                const int32_t *p_prev = (const int32_t *)(ans1 + (i - s));
                const int32_t *p_cur_r = (const int32_t *)(ans1 + i);
                int32_t *p_cur_w = (int32_t *)(ans1 + i);

                vint32m1_t vprev = __riscv_vle32_v_i32m1(p_prev, vl);
                vint32m1_t vcur = __riscv_vle32_v_i32m1(p_cur_r, vl);
                vint32m1_t vcand = __riscv_vadd_vx_i32m1(vprev, 1, vl);
                vint32m1_t vnewv = __riscv_vmin_vv_i32m1(vcur, vcand, vl);
                __riscv_vse32_v_i32m1(p_cur_w, vnewv, vl);

                i += (int)vl;
            }
        }

        if (s & 1) {
            int i = prefix_max;
            while (i <= max) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(max - i + 1));
                const int32_t *p_prev = (const int32_t *)(ans2 + (i - s));
                const int32_t *p_cur_r = (const int32_t *)(ans2 + i);
                int32_t *p_cur_w = (int32_t *)(ans2 + i);

                vint32m1_t vprev = __riscv_vle32_v_i32m1(p_prev, vl);
                vint32m1_t vcur = __riscv_vle32_v_i32m1(p_cur_r, vl);
                vint32m1_t vcand = __riscv_vadd_vx_i32m1(vprev, 1, vl);
                vint32m1_t vnewv = __riscv_vmin_vv_i32m1(vcur, vcand, vl);
                __riscv_vse32_v_i32m1(p_cur_w, vnewv, vl);

                i += (int)vl;
            }
        }
    }
}
