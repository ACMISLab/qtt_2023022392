/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6823
 * Dataset record id: teacher::codenet_5e10f21e3ba5abfa_variant_a::grounded_direct_v1
 * sample_id: codenet_5e10f21e3ba5abfa_variant_a
 * split: val
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int select_unique_sink_weighted(const int *edges, int edge_count, int edge_stride, int node_count, int *incoming, int *outgoing) {
    if (!edges || !incoming || !outgoing || edge_count < 0 || edge_stride < 2 || node_count <= 0) {
        return -1;
    }

    for (int i = 0; i < node_count; ++i) {
        incoming[i] = 0;
        outgoing[i] = 0;
    }

    for (int e = 0; e < edge_count; ++e) {
        const int *rec = edges + e * edge_stride;
        int from = rec[0];
        int to = rec[1];
        int weight = (edge_stride > 2) ? rec[2] : 1;

        if (weight <= 0 || from == to) {
            continue;
        }

        if ((unsigned)from < (unsigned)node_count && (unsigned)to < (unsigned)node_count) {
            outgoing[from] += weight;
            incoming[to] += weight;
        }
    }

    long long total_incoming = 0;
    for (int i = 0; i < node_count; i += 2) {
        total_incoming += incoming[i];
    }
    for (int i = 1; i < node_count; i += 2) {
        total_incoming += incoming[i];
    }

    int threshold = (int)(total_incoming / node_count);
    int candidate = -1;
    int best_balance = 0;
    int tie = 0;

    for (int i = 0; i < node_count; ++i) {
        int balance = incoming[i] - outgoing[i];
        if (outgoing[i] == 0 && incoming[i] >= threshold) {
            if (candidate == -1 || balance > best_balance) {
                candidate = i;
                best_balance = balance;
                tie = 0;
            } else if (balance == best_balance) {
                tie = 1;
            }
        }
    }

    if (candidate == -1 || tie) {
        return -1;
    }

    int dominance = 0;
    for (int i = 0; i < node_count; ++i) {
        if (i == candidate) {
            continue;
        }
        dominance += incoming[candidate] - incoming[i];
        if (dominance < 0) {
            return -1;
        }
    }

    return candidate;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int select_unique_sink_weighted(const int *edges, int edge_count, int edge_stride, int node_count, int *incoming, int *outgoing) {
    if (!edges || !incoming || !outgoing || edge_count < 0 || edge_stride < 2 || node_count <= 0) {
        return -1;
    }

    for (int i = 0; i < node_count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(node_count - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(incoming + i, vz, vl);
        __riscv_vse32_v_i32m1(outgoing + i, vz, vl);
        i += (int)vl;
    }

    for (int e = 0; e < edge_count; ++e) {
        const int *rec = edges + (ptrdiff_t)e * (ptrdiff_t)edge_stride;
        int from = rec[0];
        int to = rec[1];
        int weight = (edge_stride > 2) ? rec[2] : 1;

        if (weight <= 0 || from == to) {
            continue;
        }

        if ((unsigned)from < (unsigned)node_count && (unsigned)to < (unsigned)node_count) {
            outgoing[from] += weight;
            incoming[to] += weight;
        }
    }

    long long total_incoming = 0;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)node_count);
    int i = 0;
    int vec_end = (int)(node_count - (node_count % (int)vlmax));
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);
    for (; i < vec_end; i += (int)vlmax) {
        vint32m1_t vin = __riscv_vle32_v_i32m1(incoming + i, vlmax);
        vint64m2_t vw = __riscv_vwadd_vx_i64m2(vin, 0, vlmax);
        vsum = __riscv_vadd_vv_i64m2(vsum, vw, vlmax);
    }
    for (; i < node_count; ++i) {
        total_incoming += incoming[i];
    }
    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vrsum = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero, vlmax);
    total_incoming += (long long)__riscv_vmv_x_s_i64m1_i64(vrsum);

    int threshold = (int)(total_incoming / node_count);
    int candidate = -1;
    int best_balance = 0;
    int tie = 0;

    for (int i = 0; i < node_count; ++i) {
        int balance = incoming[i] - outgoing[i];
        if (outgoing[i] == 0 && incoming[i] >= threshold) {
            if (candidate == -1 || balance > best_balance) {
                candidate = i;
                best_balance = balance;
                tie = 0;
            } else if (balance == best_balance) {
                tie = 1;
            }
        }
    }

    if (candidate == -1 || tie) {
        return -1;
    }

    int dominance = 0;
    for (int i = 0; i < node_count; ++i) {
        if (i == candidate) {
            continue;
        }
        dominance += incoming[candidate] - incoming[i];
        if (dominance < 0) {
            return -1;
        }
    }

    return candidate;
}
