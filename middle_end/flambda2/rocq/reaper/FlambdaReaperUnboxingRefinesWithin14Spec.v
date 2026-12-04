(******************************************************************************
 *                                  OxCaml                                    *
 * -------------------------------------------------------------------------- *
 *                               MIT License                                  *
 *                                                                            *
 * Copyright (c) 2026 Jane Street Group LLC                                   *
 * opensource-contacts@janestreet.com                                         *
 *                                                                            *
 * Permission is hereby granted, free of charge, to any person obtaining a    *
 * copy of this software and associated documentation files (the "Software"), *
 * to deal in the Software without restriction, including without limitation  *
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,   *
 * and/or sell copies of the Software, and to permit persons to whom the      *
 * Software is furnished to do so, subject to the following conditions:       *
 *                                                                            *
 * The above copyright notice and this permission notice shall be included    *
 * in all copies or substantial portions of the Software.                     *
 *                                                                            *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR *
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,   *
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL    *
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER *
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING    *
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER        *
 * DEALINGS IN THE SOFTWARE.                                                  *
 ******************************************************************************)

(* The check [analysis_within_read] of
   FlambdaReaperUnboxingRefinesWithin9Spec.v with the positions of the
   parameters and of the arguments renamed as well as the nodes, so that a
   first rebuild that deletes a parameter before a kept one, and the
   argument at its position, passes it.

   This file is to be reviewed: [position_map], [moved],
   [move_positions], [kept_positions], [moved_positions_ok],
   [analysis_within_pos], the statements and the examples. The proofs are
   in FlambdaReaperUnboxingRefinesWithin14Proofs.v, which needs no
   review.

   The positions. The rules read the position of a parameter or an
   argument only to match an argument fact with a parameter fact
   ([alias_parameter_usage], [alias_argument_source] of
   FlambdaReaperGraphSpec.closed): the argument [(f, i, w)] of a call
   witness [w] and the parameter [(b, i, t)] of a witness [b] of code
   that [w] is a usage of, or a source of, with the same [i]. A first
   rebuild that deletes the parameter [k] of code (and the argument [k] of
   its direct calls) gives the kept parameters after it, in the witness of
   known arity of the code, and the kept arguments after it, in the call
   witnesses of its direct calls, the position one less. A position map
   [pm] takes, per witness node of the first rebuilt unit, each position
   to the one of the unit; [kept_positions keep] is the map of a code
   whose parameters [keep] says kept or deleted, the [j]-th kept one taken
   to its position in the unit. The witnesses of unknown arity of the code
   keep their positions where the arity of the rebuilt code keeps the
   group of a deleted parameter, empty
   (FlambdaReaperUnboxingRefinesWithin13CcSpec.v).

   The check, [analysis_within_pos is_local r pm F1 F T]: the facts [F1]
   of the first rebuilt unit with their positions moved by [pm]
   ([move_positions pm F1]) pass [analysis_within_read] with the renaming
   [r] of the nodes, and [pm] moves the positions of an argument and of a
   parameter that a rule may match, in the tables pulled from the unit's,
   to the same position ([moved_positions_ok]).
   - [positions_closed_statement]: where the check holds, the tables of
     [read_closed_statement] for the moved facts, pulled from the unit's,
     are closed under the rules on [F1], and [local_reads_used] holds of
     them.
   - [positions_used_reach_covered_statement]: [used_reach_covered] holds
     of [F1] and these tables.
   - The six statements of FlambdaReaperUnboxingRefinesWithin9Spec.v with
     the new check: [positions_flow3_refines_cc_statement],
     [positions_flow3_observably_local_statement],
     [positions_flow3_refines_observably_statement],
     [positions_never_refines_cc_statement],
     [positions_never_observably_local_statement] and
     [positions_never_refines_observably_statement].
   - [positions_identity_statement]: with no position moved, the check is
     [analysis_within_read]; every unit that passes [analysis_within_read]
     passes it.
   - [cc_leading_positions_example_statement]: the unit of
     [cc_leading_param_example_statement] of
     FlambdaReaperUnboxingRefinesWithin13CcSpec.v, which fails
     [analysis_within_read] for every renaming, passes the new check with
     the renaming that takes the parameter node of the kept parameter to
     its node in the unit and shifts the made nodes after it by one, and
     the map [kept_positions [false; true]] at the witness of known arity
     of the code and at the call witness of the call.
   - [cc_leading_refines_example_statement] ([CcLeadingRefines]): a unit
     whose first rebuild makes a call direct and deletes the first of the
     two parameters of the code, and the first argument of the call. It
     fails [analysis_within_read] for every renaming that [renaming_ok]
     allows, passes the new check, and meets every other premise of
     [positions_flow3_refines_observably_statement], with no code in
     [cannot_change] ([derive_cannot_change] gives none): it refines its
     rebuilt unit up to observation. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaPrimitiveModel FlambdaMapSpec FlambdaValueSpec FlambdaSemanticsSpec
  FlambdaWellFormedSpec
  FlambdaBindersSpec FlambdaRenameApartSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaUnusedStaticsSpec FlambdaReaperUnboxingRefinesSpec
  FlambdaReaperLeast FlambdaReaperLeastSpec FlambdaReaperLocalFields
  FlambdaReaperLocalFieldsSpec FlambdaReaperUnboxingRefinesCallsSpec
  FlambdaReaperUnboxingRefinesReachSpec
  FlambdaReaperUnboxingRefinesReach2Spec
  FlambdaReaperUnboxingRefinesReach3Spec
  FlambdaReaperUnboxingRefinesNeverSpec
  FlambdaReaperUnboxingRefinesUnitFlowSpec
  FlambdaReaperUnboxingRefinesWithinSpec
  FlambdaReaperUnboxingRefinesWithin2Spec
  FlambdaReaperUnboxingRefinesWithin3Spec
  FlambdaReaperUnboxingRefinesWithin4Spec
  FlambdaReaperUnboxingRefinesWithin9Spec
  FlambdaReaperUnboxingRefinesWithin13CcSpec.
From OxCamlFlambda2 Require FlambdaReaperCallingConventionsSpec
  FlambdaReaperNeverReturnsSpec.
Import ListNotations.

(* ======================================================================== *)
(* The positions                                                            *)
(* ======================================================================== *)

(* Per witness node, pairs of a position and its image. *)
Definition position_map : Type := list (node * list (nat * nat)).

(* The image of the position [i] of the witness [w]: that of the first
   pair of [i] in the map of the first pair of [w] in [pm], if any. *)
Definition moved (pm : position_map) (w : node) (i : nat) : nat :=
  match find (fun p => node_eqb (fst p) w) pm with
  | Some (_, l) =>
    match find (fun p => Nat.eqb (fst p) i) l with
    | Some (_, j) => j
    | None => i
    end
  | None => i
  end.

(* The facts of [F], the position of each argument moved by the map of
   its call witness, and that of each parameter by the map of its
   witness. *)
Definition move_positions (pm : position_map) (F : facts) : facts :=
  {| f_alias := f_alias F;
     f_use := f_use F;
     f_accessor := f_accessor F;
     f_constructor := f_constructor F;
     f_argument :=
       map (fun '(a, i, w) => (a, moved pm w i, w)) (f_argument F);
     f_parameter :=
       map (fun '(b, i, t) => (b, moved pm b i, t)) (f_parameter F);
     f_propagate := f_propagate F;
     f_alias_if_any_source := f_alias_if_any_source F;
     f_any_usage := f_any_usage F;
     f_any_source := f_any_source F;
     f_any_source_if_used := f_any_source_if_used F;
     f_zero_alloc_source := f_zero_alloc_source F |}.

(* The map of the positions of code whose parameters [keep] says kept
   ([true]) or deleted: the [j]-th kept parameter, from [j], to its
   position, from [k]. *)
Fixpoint kept_positions_from (k j : nat) (keep : list bool)
    : list (nat * nat) :=
  match keep with
  | [] => []
  | true :: rest => (j, k) :: kept_positions_from (S k) (S j) rest
  | false :: rest => kept_positions_from (S k) j rest
  end.

Definition kept_positions (keep : list bool) : list (nat * nat) :=
  kept_positions_from 0 0 keep.

(* An argument [(_, i, w)] and a parameter [(b, i, _)] of [F1] that a rule
   matches in [S] ([alias_parameter_usage]: [b] has the usage [w] and no
   any usage; [alias_argument_source]: [w] has the source [b] and no any
   source) have their positions moved to the same one. *)
Definition moved_positions_ok (pm : position_map) (F1 : facts)
    (S : solution) : bool :=
  forallb
    (fun '(_, i, w) =>
       forallb
         (fun '(b, i', _) =>
            negb (Nat.eqb i' i
                  && ((s_usages S b w && negb (s_any_usage S b))
                      || (s_sources S w b && negb (s_any_source S w))))
            || Nat.eqb (moved pm b i) (moved pm w i))
         (f_parameter F1))
    (f_argument F1).

(* ======================================================================== *)
(* The check                                                                *)
(* ======================================================================== *)

(* [analysis_within_read] of the facts of [F1] with their positions moved
   by [pm], whose moves agree where the rules match positions in the
   tables pulled from the unit's. *)
Definition analysis_within_pos (is_local : field -> bool)
    (r : list (node * node)) (pm : position_map) (F1 F : facts)
    (T : tables) : bool :=
  analysis_within_read is_local r (move_positions pm F1) F T
  && moved_positions_ok pm F1
       (solution_of_tables
          (pull_tables r
             (read_tables is_local F T
                (rename_facts r (move_positions pm F1))))).

(* With no position moved, the check is [analysis_within_read]. *)
Definition positions_identity_statement : Prop :=
  ∀ (is_local : field -> bool) (r : list (node * node)) (F1 F : facts)
    (T : tables),
    analysis_within_pos is_local r [] F1 F T
    = analysis_within_read is_local r F1 F T.

(* ======================================================================== *)
(* The tables of the first rebuilt unit                                     *)
(* ======================================================================== *)

Definition positions_closed_statement : Prop :=
  ∀ (is_local : field -> bool) (r : list (node * node))
    (pm : position_map) (F1 F : facts) (T : tables),
    analysis_within_pos is_local r pm F1 F T = true ->
    check_closed is_local F T = true ->
    check_local_reads_used is_local F T = true ->
    closed is_local (graph_of_facts F1)
      (solution_of_tables
         (pull_tables r
            (read_tables is_local F T
               (rename_facts r (move_positions pm F1)))))
    ∧ local_reads_used is_local (graph_of_facts F1)
        (solution_of_tables
           (pull_tables r
              (read_tables is_local F T
                 (rename_facts r (move_positions pm F1))))).

Definition positions_used_reach_covered_statement : Prop :=
  ∀ (is_local : field -> bool) (r : list (node * node))
    (pm : position_map) (F1 F : facts) (T : tables) (e : expr),
    renaming_ok r e = true ->
    analysis_within_pos is_local r pm F1 F T = true ->
    used_reach_covered F T F1
      (pull_tables r
         (read_tables is_local F T (rename_facts r (move_positions pm F1))))
      e
    = true.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

(* The statements of FlambdaReaperUnboxingRefinesWithin9Spec.v with
   [analysis_within_pos] in place of [analysis_within_read]. *)
Definition positions_flow3_refines_cc_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool) (r : list (node * node))
    (pm : position_map),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_local_reads_used is_local (traverse_unit flag u e) T = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    renaming_ok r e = true ->
    analysis_within_pos is_local r pm
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      (traverse_unit flag u e) T
    = true ->
    calls_unboxing_unit_flow3_nr nr (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition positions_flow3_observably_local_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool) (r : list (node * node))
    (pm : position_map),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_local_reads_used is_local (traverse_unit flag u e) T = true ->
    check_field_used_exact is_local (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    renaming_ok r e = true ->
    analysis_within_pos is_local r pm
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      (traverse_unit flag u e) T
    = true ->
    calls_unboxing_unit_flow3_nr nr (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition positions_flow3_refines_observably_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool) (r : list (node * node))
    (pm : position_map),
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_field_used_exact is_local (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    renaming_ok r e = true ->
    analysis_within_pos is_local r pm
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      (traverse_unit flag u e) T
    = true ->
    calls_unboxing_unit_flow3_nr nr (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition positions_never_refines_cc_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (r : list (node * node)) (pm : position_map),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_local_reads_used is_local (traverse_unit flag u e) T = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    renaming_ok r e = true ->
    analysis_within_pos is_local r pm
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      (traverse_unit flag u e) T
    = true ->
    calls_unboxing_unit_never_nr
      (FlambdaReaperNeverReturnsSpec.used_never_returns (solution_of_tables T)
         (unit_code_deps flag u e))
      (traverse_unit flag u e) T cannot_change (unit_code_deps flag u e)
      dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition positions_never_observably_local_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (r : list (node * node)) (pm : position_map),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_local_reads_used is_local (traverse_unit flag u e) T = true ->
    check_field_used_exact is_local (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    renaming_ok r e = true ->
    analysis_within_pos is_local r pm
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      (traverse_unit flag u e) T
    = true ->
    calls_unboxing_unit_never_nr
      (FlambdaReaperNeverReturnsSpec.used_never_returns (solution_of_tables T)
         (unit_code_deps flag u e))
      (traverse_unit flag u e) T cannot_change (unit_code_deps flag u e)
      dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition positions_never_refines_observably_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (r : list (node * node)) (pm : position_map),
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_field_used_exact is_local (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    renaming_ok r e = true ->
    analysis_within_pos is_local r pm
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      (traverse_unit flag u e) T
    = true ->
    calls_unboxing_unit_never_nr
      (FlambdaReaperNeverReturnsSpec.used_never_returns (solution_of_tables T)
         (unit_code_deps flag u e))
      (traverse_unit flag u e) T cannot_change (unit_code_deps flag u e)
      dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

(* ======================================================================== *)
(* The example                                                              *)
(* ======================================================================== *)

(* For the unit of [CcLeadingExample], whose first rebuild deletes the
   first parameter of code 20 and the first argument of its call: the
   renaming takes the parameter node [m 6] of the kept parameter [x32] to
   its node [m 7] in the unit, and each made node from [m 7] on to the
   next one; the map moves the position 0 to 1 at the witness of known
   arity [m 7] of the code and at the call witness [m 11] of the call. *)
Module CcLeadingPositions.

Local Open Scope positive_scope.

Definition r : list (node * node) :=
  (Node_made 6, Node_made 7) :: CcTrailingExample.shift.

Definition pm : position_map :=
  [(Node_made 7, kept_positions [false; true]);
   (Node_made 11, kept_positions [false; true])].

End CcLeadingPositions.

Definition cc_leading_positions_example_statement : Prop :=
  renaming_ok CcLeadingPositions.r CcLeadingExample.unit_expr = true
  ∧ kept_positions [false; true] = [(0, 1)]
  ∧ option_map cd_known_arity_call_witness
      (lookup 20%positive
         (unit_code_deps Auto FlambdaReaperUnboxing.Examples.interface
            CcLeadingExample.first))
    = Some (Node_made 7%positive)
  ∧ inb node_nat_node_eq_dec
      (Node_variable 16%positive, 0, Node_made 11%positive)
      (f_argument CcLeadingExample.facts1)
    = true
  ∧ analysis_within_pos (fun _ => false) CcLeadingPositions.r
      CcLeadingPositions.pm CcLeadingExample.facts1 CcLeadingExample.facts
      CcLeadingExample.tables
    = true.

(* A unit whose first rebuild makes a call direct and deletes the first
   parameter of the code, which has two, and the first argument of the
   call: code 50 returns its second parameter [x42], its first [x40] has no
   use; the unit binds the closure [x60] of the code and calls it with the
   arity known, given the constants 5 and 7, into the handler 20, which
   returns its parameter. The renaming takes the parameter node [m 6] of
   [x42] to its node [m 7] in the unit, the made nodes from [m 7] to [m 13]
   to the next one, the fresh node of the closure of the direct call to
   [x60] and that of its witness to the widget [m 14] of the call of the
   unit; the map moves the position 0 to 1 at the witness of known arity
   [m 7] of the code and at the call witness [m 11]. *)
Module CcLeadingRefines.

Import FlambdaReaperUnboxing.Examples.
Local Open Scope positive_scope.

Definition metadata : code_metadata :=
  make_code_metadata [Singleton Value; Singleton Value] [Singleton Value].

Definition call : apply_expr :=
  {| ap_callee := Var 60; ap_call_kind := Indirect_known_arity None;
     ap_args := [int 5; int 7]; ap_continuation := 20;
     ap_exn_continuation := 2; ap_exn_extra_args := [];
     ap_args_arity := [Singleton Value; Singleton Value];
     ap_return_arity := [Singleton Value] |}.

Definition unit_expr : expr :=
  Let_static
    [Bind_code 50 (Code [40; 42] 41 3 4 metadata (return_to 3 [Var 42]))]
    (Let 60 Value (Closure_of_set 70 [(70, 50)] [])
       (SettledExample.handler 20 30 (return_to 1 [Var 30]) (Apply call))).

Definition facts : facts := traverse_unit Auto interface unit_expr.

Definition tables : tables :=
  match compute_least no_local facts 40 with
  | Some T => T
  | None => empty_tables
  end.

Definition cannot_change : list node :=
  FlambdaReaperCallingConventions.derive_cannot_change facts tables.

Definition code_deps : finite_map code_dep :=
  unit_code_deps Auto interface unit_expr.

Definition first : expr :=
  first_rebuild Auto interface unit_expr tables cannot_change true.

Definition facts1 : FlambdaReaperGraphSpec.facts :=
  traverse_unit Auto interface first.

Definition r : list (node * node) :=
  map (fun '(a, b) => (Node_made a, Node_made b))
    [(6, 7); (7, 8); (8, 9); (9, 10); (10, 11); (11, 12); (12, 13);
     (13, 14)]
  ++ [(Node_made 14, Node_variable 60); (Node_made 15, Node_made 14)].

Definition pm : position_map :=
  [(Node_made 7, kept_positions [false; true]);
   (Node_made 11, kept_positions [false; true])].

End CcLeadingRefines.

(* The unit changes the calling convention of code 50 ([cannot_change] is
   empty) and deletes its first parameter; it fails [analysis_within_read]
   for every renaming that [renaming_ok] allows, passes the new check with
   the renaming and the map given, and so refines its rebuilt unit up to
   observation ([positions_flow3_refines_observably_statement]). *)
Definition cc_leading_refines_example_statement : Prop :=
  CcLeadingRefines.cannot_change = []
  ∧ option_map cd_params
      (lookup 50%positive
         (unit_code_deps Auto FlambdaReaperUnboxing.Examples.interface
            CcLeadingRefines.unit_expr))
    = Some [Node_made 6%positive; Node_made 7%positive]
  ∧ option_map cd_params
      (lookup 50%positive
         (unit_code_deps Auto FlambdaReaperUnboxing.Examples.interface
            CcLeadingRefines.first))
    = Some [Node_made 6%positive]
  ∧ (∀ r : list (node * node),
       renaming_ok r CcLeadingRefines.unit_expr = true ->
       analysis_within_read (fun _ => false) r CcLeadingRefines.facts1
         CcLeadingRefines.facts CcLeadingRefines.tables
       = false)
  ∧ renaming_ok CcLeadingRefines.r CcLeadingRefines.unit_expr = true
  ∧ analysis_within_pos (fun _ => false) CcLeadingRefines.r
      CcLeadingRefines.pm CcLeadingRefines.facts1 CcLeadingRefines.facts
      CcLeadingRefines.tables
    = true
  ∧ calls_unboxing_unit_flow3_nr (fun _ => false) CcLeadingRefines.facts
      CcLeadingRefines.tables CcLeadingRefines.cannot_change
      CcLeadingRefines.code_deps [] [] CcLeadingRefines.unit_expr
    = true
  ∧ program_refines_observably CcLeadingRefines.unit_expr
      (rebuild_unit_unbox_fixed CcLeadingRefines.facts
         CcLeadingRefines.tables CcLeadingRefines.cannot_change
         CcLeadingRefines.code_deps [] [] true CcLeadingRefines.unit_expr).
