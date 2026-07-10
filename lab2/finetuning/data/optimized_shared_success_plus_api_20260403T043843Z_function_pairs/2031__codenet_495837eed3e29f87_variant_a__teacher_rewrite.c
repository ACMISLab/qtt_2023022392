/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2031
 * Dataset record id: teacher::codenet_495837eed3e29f87_variant_a::grounded_direct_v1
 * sample_id: codenet_495837eed3e29f87_variant_a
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
int reduce_strided_prime_signal(const int *input, int count, int stride, unsigned char *prime_state, int state_len, int *signal_out) {
    if (input == 0 || signal_out == 0 || count <= 0) {
        return 0;
    }

    int step = (stride > 0) ? stride : 1;
    int total = 0;

    for (int i = 0; i < count; ++i) {
        int x = input[i * step];
        int is_prime = 0;

        if (x >= 2) {
            if (prime_state != 0 && x < state_len && prime_state[x] != 0) {
                is_prime = (prime_state[x] == 1);
            } else {
                is_prime = 1;
                for (int d = 2; d * d <= x; ++d) {
                    if (x % d == 0) {
                        is_prime = 0;
                        break;
                    }
                }
                if (prime_state != 0 && x < state_len) {
                    prime_state[x] = (unsigned char)(is_prime ? 1 : 2);
                }
            }
        } else if (prime_state != 0 && x >= 0 && x < state_len) {
            prime_state[x] = 2;
        }

        signal_out[i] = is_prime ? x : -x;

        if ((i & 1) == 0) {
            total += signal_out[i];
        } else if (signal_out[i] > 0) {
            total += signal_out[i] / 2;
        } else {
            total -= signal_out[i];
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_prime_signal(const int *input, int count, int stride, unsigned char *prime_state, int state_len, int *signal_out)
{
    if (input == 0 || signal_out == 0 || count <= 0) {
        return 0;
    }

    int step = (stride > 0) ? stride : 1;

    for (int i = 0; i < count; ++i) {
        int x = input[i * step];
        int is_prime = 0;

        if (x >= 2) {
            if (prime_state != 0 && x < state_len && prime_state[x] != 0) {
                is_prime = (prime_state[x] == 1);
            } else {
                is_prime = 1;
                for (int d = 2; d * d <= x; ++d) {
                    if (x % d == 0) {
                        is_prime = 0;
                        break;
                    }
                }
                if (prime_state != 0 && x < state_len) {
                    prime_state[x] = (unsigned char)(is_prime ? 1 : 2);
                }
            }
        } else if (prime_state != 0 && x >= 0 && x < state_len) {
            prime_state[x] = 2;
        }

        signal_out[i] = is_prime ? x : -x;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));

        vint32m1_t vsig = __riscv_vle32_v_i32m1((const int32_t *)(signal_out + i), vl);

        vuint32m1_t vix = __riscv_vid_v_u32m1(vl);
        vix = __riscv_vadd_vx_u32m1(vix, (uint32_t)i, vl);
        vix = __riscv_vand_vx_u32m1(vix, 1u, vl);
        vbool32_t m_odd = __riscv_vmsne_vx_u32m1_b32(vix, 0u, vl);

        vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(vsig, 0, vl);
        vint32m1_t vneg = __riscv_vneg_v_i32m1(vsig, vl);
        vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vsig, 1, vl);
        vint32m1_t vodd = __riscv_vmerge_vvm_i32m1(vneg, vhalf, m_pos, vl);

        vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vsig, vodd, m_odd, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vl);
        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t out[1];
    __riscv_vse32_v_i32m1(out, vred, 1);
    return (int)out[0];
}
