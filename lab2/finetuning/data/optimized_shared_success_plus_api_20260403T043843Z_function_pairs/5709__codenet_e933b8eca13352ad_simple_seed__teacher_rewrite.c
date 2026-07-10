/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5709
 * Dataset record id: teacher::codenet_e933b8eca13352ad_simple_seed::grounded_direct_v1
 * sample_id: codenet_e933b8eca13352ad_simple_seed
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
int find_unique_nonzero_index(int *restrict pepole, const int *restrict remove_mask, int n) {
    int ans = -1;
    int check = 0;
    int done = 0;

    for (int i = 0; i < n && !done; ++i) {
        if (remove_mask[i] != 0) {
            pepole[i] = 0;
        } else {
            check = 0;
            for (int j = 0; j < n; ++j) {
                int alive = (pepole[j] != 0);
                ans = alive ? j : ans;
                check += alive;
            }
            done = (check == 1);
        }
    }

    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_unique_nonzero_index(int *restrict pepole, const int *restrict remove_mask, int n)
{
    int ans = -1;
    int done = 0;

    if (n <= 0) {
        return -1;
    }

    int cached_check = 0;
    int cached_ans_scan = ans;
    int state_changed = 1;

    for (int i = 0; i < n && !done; ++i) {
        if (remove_mask[i] != 0) {
            pepole[i] = 0;
            state_changed = 1;
        } else {
            if (state_changed) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)n);

                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                vuint32m1_t vzerou = __riscv_vmv_v_x_u32m1(0, vl);

                vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);
                vuint32m1_t vmax = vzerou;
                vuint32m1_t vidx = __riscv_vid_v_u32m1(vl);

                int j = 0;
                int vec_n = n - (n % (int)vl);
                for (; j < vec_n; j += (int)vl) {
                    vint32m1_t vpe = __riscv_vle32_v_i32m1((const int32_t *)(pepole + j), vl);
                    vbool32_t malive = __riscv_vmsne_vx_i32m1_b32(vpe, 0, vl);

                    vint32m1_t valive = __riscv_vmerge_vxm_i32m1(vzero, 1, malive, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, valive, vl);

                    vuint32m1_t vind = __riscv_vadd_vx_u32m1(vidx, (uint32_t)j, vl);
                    vuint32m1_t vsel = __riscv_vmerge_vvm_u32m1(vzerou, vind, malive, vl);
                    vmax = __riscv_vmaxu_vv_u32m1(vmax, vsel, vl);
                }

                vint32m1_t vsum_red = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vl);
                int check = (int)__riscv_vmv_x_s_i32m1_i32(vsum_red);

                vuint32m1_t vmax_red = __riscv_vredmaxu_vs_u32m1_u32m1(vmax, vzerou, vl);
                int last = (int)__riscv_vmv_x_s_u32m1_u32(vmax_red);

                for (; j < n; ++j) {
                    if (pepole[j] != 0) {
                        check += 1;
                        last = j;
                    }
                }

                cached_check = check;
                cached_ans_scan = (check != 0) ? last : ans;
                state_changed = 0;
            }

            if (cached_check != 0) {
                ans = cached_ans_scan;
            }
            done = (cached_check == 1);
        }
    }

    return ans;
}
