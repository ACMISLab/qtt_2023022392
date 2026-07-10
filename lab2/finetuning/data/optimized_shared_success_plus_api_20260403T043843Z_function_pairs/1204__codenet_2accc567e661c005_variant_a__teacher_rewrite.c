/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1204
 * Dataset record id: teacher::codenet_2accc567e661c005_variant_a::grounded_direct_v1
 * sample_id: codenet_2accc567e661c005_variant_a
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
int reduce_stride_candidates(int *data, int n, int *alive, int *picked, int picked_cap) {
    if (!data || !alive || !picked || n <= 1 || picked_cap <= 0) {
        return 0;
    }

    int picked_count = 0;
    int score = 0;

    for (int i = 1; i < n; ++i) {
        if (!alive[i]) {
            continue;
        }

        if (data[i] >= data[i - 1]) {
            if (picked_count < picked_cap) {
                picked[picked_count] = i;
            }
            ++picked_count;
            score += data[i];

            for (int j = i + i; j < n; j += i) {
                if (!alive[j]) {
                    continue;
                }

                if (data[j] <= data[i]) {
                    alive[j] = 0;
                } else {
                    data[j] -= data[i] / (1 + (j - i) / i);
                }
            }
        } else if (i % 3 == 0) {
            alive[i] = 0;
        }
    }

    int stored = picked_count < picked_cap ? picked_count : picked_cap;
    for (int k = 0; k < stored; ++k) {
        int idx = picked[k];
        if (alive[idx]) {
            score += data[idx] * (k + 1);
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_stride_candidates(int *data, int n, int *alive, int *picked, int picked_cap)
{
    if (!data || !alive || !picked || n <= 1 || picked_cap <= 0) {
        return 0;
    }

    int picked_count = 0;
    int score = 0;

    for (int i = 1; i < n; ++i) {
        if (!alive[i]) {
            continue;
        }

        if (data[i] >= data[i - 1]) {
            if (picked_count < picked_cap) {
                picked[picked_count] = i;
            }
            ++picked_count;
            score += data[i];

            int base = data[i];
            for (int j = i + i; j < n; j += i) {
                if (!alive[j]) {
                    continue;
                }
                if (data[j] <= base) {
                    alive[j] = 0;
                } else {
                    int mm = j / i;
                    data[j] -= base / mm;
                }
            }
        } else if (i % 3 == 0) {
            alive[i] = 0;
        }
    }

    int stored = picked_count < picked_cap ? picked_count : picked_cap;
    if (stored <= 0) {
        return score;
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    int k = 0;
    if ((int)vlmax > 0) {
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

        int step = (int)vlmax;
        for (; k + step <= stored; k += step) {
            vint32m1_t vpicked = __riscv_vle32_v_i32m1((const int32_t *)(picked + k), vlmax);
            vuint32m1_t voff =
                __riscv_vmul_vx_u32m1(__riscv_vreinterpret_v_i32m1_u32m1(vpicked),
                                      (uint32_t)sizeof(int32_t), vlmax);

            vint32m1_t valive = __riscv_vluxei32_v_i32m1((const int32_t *)alive, voff, vlmax);
            vbool32_t mask_dead = __riscv_vmseq_vx_i32m1_b32(valive, 0, vlmax);

            vint32m1_t vdata = __riscv_vluxei32_v_i32m1((const int32_t *)data, voff, vlmax);
            vuint32m1_t vweights_u = __riscv_vadd_vx_u32m1(vid, (uint32_t)(k + 1), vlmax);
            vint32m1_t vweights = __riscv_vreinterpret_v_u32m1_i32m1(vweights_u);
            vint32m1_t vterm = __riscv_vmul_vv_i32m1(vdata, vweights, vlmax);
            vint32m1_t vterm_masked = __riscv_vmerge_vxm_i32m1(vterm, 0, mask_dead, vlmax);

            vacc = __riscv_vadd_vv_i32m1(vacc, vterm_masked, vlmax);
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        int32_t partial;
        __riscv_vse32_v_i32m1(&partial, vsum, 1);
        score += (int)partial;
    }

    for (; k < stored; ++k) {
        int idx = picked[k];
        if (alive[idx]) {
            score += data[idx] * (k + 1);
        }
    }

    return score;
}
