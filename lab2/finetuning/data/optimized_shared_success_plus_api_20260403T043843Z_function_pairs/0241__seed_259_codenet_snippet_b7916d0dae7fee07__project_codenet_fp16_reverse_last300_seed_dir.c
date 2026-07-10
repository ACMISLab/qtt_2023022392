/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0241
 * Dataset record id: seed_259_codenet_snippet_b7916d0dae7fee07
 * sample_id: seed_259_codenet_snippet_b7916d0dae7fee07
 * split: train
 * source: project_codenet_fp16_reverse_last300_seed_dir
 * source_origin: project_codenet_cpp1000_fp16acc32_seed_files_reverse_last300
 * profile_bucket: 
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
int seed_fn_259_codenet_snip(const _Float16 *restrict pos, const _Float16 *restrict hp, int n, float range, float attack) {
    if (n <= 0 || attack <= 0.0f) {
        return 0;
    }
    float active_sum = 0.0f;
    int head = 0;
    int tail = 0;
    int actions = 0;
    float expire_pos[n];
    float damage_q[n];
    for (int i = 0; i < n; ++i) {
        float xi = (float)pos[i];
        while (head < tail) {
            if (expire_pos[head] < xi) {
                active_sum -= damage_q[head];
                head += 1;
            } else {
                break;
            }
        }
        float remaining = (float)hp[i] - active_sum;
        if (remaining > 0.0f) {
            int need = (int)(remaining / attack);
            if ((float)need * attack < remaining) {
                need += 1;
            }
            float add = (float)need * attack;
            active_sum += add;
            expire_pos[tail] = xi + 2.0f * range;
            damage_q[tail] = add;
            tail += 1;
            actions += need;
        }
    }
    return actions;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int seed_fn_259_codenet_snip(const _Float16 *restrict pos, const _Float16 *restrict hp, int n, float range, float attack) {
    if (n <= 0 || attack <= 0.0f) {
        return 0;
    }
    float active_sum = 0.0f;
    int head = 0;
    int tail = 0;
    int actions = 0;
    float expire_pos[n];
    float damage_q[n];
    for (int i = 0; i < n; ++i) {
        float xi = (float)pos[i];
        while (head < tail) {
            size_t remain = (size_t)(tail - head);
            size_t vl = __riscv_vsetvl_e32m4(remain);
            vfloat32m4_t vexp = __riscv_vle32_v_f32m4(expire_pos + head, vl);
            vbool8_t mstop = __riscv_vmfge_vf_f32m4_b8(vexp, xi, vl);
            long first = __riscv_vfirst_m_b8(mstop, vl);
            if (first == 0) {
                break;
            }
            size_t consume = (first < 0) ? vl : (size_t)first;
            for (size_t j = 0; j < consume; ++j) {
                active_sum -= damage_q[head + (int)j];
            }
            head += (int)consume;
        }
        float remaining = (float)hp[i] - active_sum;
        if (remaining > 0.0f) {
            int need = (int)(remaining / attack);
            if ((float)need * attack < remaining) {
                need += 1;
            }
            float add = (float)need * attack;
            active_sum += add;
            expire_pos[tail] = xi + 2.0f * range;
            damage_q[tail] = add;
            tail += 1;
            actions += need;
        }
    }
    return actions;
}
