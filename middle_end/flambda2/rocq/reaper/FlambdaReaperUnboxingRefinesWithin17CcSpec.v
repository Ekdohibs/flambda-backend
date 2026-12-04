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

(* The relation of the two runs of the traversal over the first rebuild,
   for units whose code the first rebuild changes by deleting its last
   parameters and keeping its results: the facts of the first rebuilt
   unit, renamed, are within the unit's up to poison, as
   FlambdaReaperUnboxingRefinesWithin5Spec.plain_within_statement says of
   units whose code all keeps its calling convention; in least tables,
   its analysis is within the unit's, and such a unit refines its rebuilt
   unit with nothing asked of the analysis of the first rebuilt unit.

   This file is to be reviewed: the checks ([kept_then_deleted],
   [trailing_code_ok], [changed_call_ok], [simple_used],
   [trailing_call_ok]), the statements and the examples. The proofs are
   in FlambdaReaperUnboxingRefinesWithin17CcProofs.v, with
   FlambdaReaperUnboxingRefinesWithin17CcSimProofs.v and
   FlambdaReaperUnboxingRefinesWithin17CcUnitProofs.v, which need no
   review.

   [plain_within_statement] asks every code id of the unit to be in
   [cannot_change], so that the first rebuild is the plain rebuild. Here
   the code of the unit may change its calling convention
   ([FlambdaReaperCallingConventions.code_calling_convention_change])
   where its decisions keep the first parameters and delete the others,
   and keep every result ([trailing_code_ok]: the code not tupled, its
   decisions of the parameters kept then deleted, those of the results
   all kept and as many as its results, and no more parameters than
   decisions); and a call of code that changes gives one value to each
   parameter, as many arguments as decisions, and returns as many
   results as the decisions keep ([changed_call_ok]). The first rebuild
   then makes the code with its first parameters and the body of code
   that keeps its calling convention, and the call with the first
   arguments, rewritten, returning to its continuation with no wrapper;
   the facts of its traversal are, renamed, those of the unit, or those
   with poison in place of a node with no use or of an argument
   (FlambdaReaperUnboxingRefinesWithin4Spec.facts_within_poison).
   Where, besides, the arguments that the first rebuild gives are those
   of the unit ([trailing_call_ok]: every argument kept for a call of
   code that keeps its calling convention, as
   FlambdaReaperUnboxingRefinesWithin10Spec.v asks
   ([FlambdaReaperUnboxingRefinesWithin5Spec.args_kept]); the arguments
   kept having a use for a call of code that changes), the least tables
   give [analysis_within] (FlambdaReaperUnboxingRefinesWithin3Spec.v),
   from which the tables of the first rebuilt unit are pulled from the
   unit's, closed, as the class asks.

   - [cc_trailing_within_statement]: [plain_within_statement] with
     [trailing_code_ok] and [changed_call_ok] in place of every code id in
     [cannot_change].
   - [cc_trailing_analysis_within_statement]: in least tables with
     [unit_poison_ok], with [trailing_call_ok], [analysis_within] holds.
   - [cc_trailing_ret_wk_refines_observably_statement] and
     [cc_trailing_never_ret_wk_refines_observably_statement]: the class
     with the return continuation of the unit described and the premises
     asked of the unit (FlambdaReaperUnboxingRefinesWithin17Spec.v), with
     these checks in place of any premise on the analysis of the first
     rebuilt unit: such a unit refines its rebuilt unit up to
     observation.
   - [cc_trailing_within_example_statement] and
     [cc_trailing_refines_example_statement]: the unit of
     [cc_trailing_param_example_statement]
     (FlambdaReaperUnboxingRefinesWithin13CcSpec.v), whose code 20 has its
     second parameter deleted, meets the checks with no code in
     [cannot_change], and so is an instance of
     [cc_trailing_within_statement] and of
     [cc_trailing_ret_wk_refines_observably_statement]. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaValueSpec FlambdaSemanticsSpec FlambdaWellFormedSpec
  FlambdaBindersSpec FlambdaWellKindedSpec FlambdaRenameApartSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaUnusedStaticsSpec FlambdaReaperUnboxingRefinesSpec
  FlambdaReaperLeast FlambdaReaperLocalFields
  FlambdaReaperUnboxingRefinesCallsSpec
  FlambdaReaperUnboxingRefinesReachSpec
  FlambdaReaperUnboxingRefinesReach2Spec
  FlambdaReaperUnboxingRefinesOver2Spec
  FlambdaReaperUnboxingRefinesReach3Spec
  FlambdaReaperUnboxingRefinesNeverSpec
  FlambdaReaperUnboxingRefinesUnitFlowSpec
  FlambdaReaperLeastSpec FlambdaReaperUnboxingRefinesWithinSpec
  FlambdaReaperUnboxingRefinesWithin2Spec
  FlambdaReaperUnboxingRefinesWithin3Spec
  FlambdaReaperUnboxingRefinesWithin4Spec
  FlambdaReaperUnboxingRefinesWithin5Spec
  FlambdaReaperUnboxingRefinesWithin13CcSpec
  FlambdaReaperUnboxingRefinesWithin16Spec.
From OxCamlFlambda2 Require FlambdaReaperCallingConventionsSpec
  FlambdaReaperNeverReturnsSpec.
Import ListNotations.

(* ======================================================================== *)
(* The checks                                                               *)
(* ======================================================================== *)

(* Decisions that keep the first parameters and delete the others. *)
Fixpoint kept_then_deleted (decisions : list param_decision) : bool :=
  match decisions with
  | [] => true
  | Keep _ :: decisions => kept_then_deleted decisions
  | Delete :: decisions => forallb (fun d => negb (is_kept d)) decisions
  end.

(* The static bindings of the unit, which come first. *)
Definition unit_code_bindings (e : expr) : list static_binding :=
  match e with
  | Let_static bindings _ => bindings
  | _ => []
  end.

(* Each code of the unit, not tupled, keeps its calling convention, or
   its decisions keep its first parameters, delete the others, and keep
   each of its results. *)
Definition trailing_code_ok (sol : solution) (cannot_change : node -> bool)
    (code_deps : finite_map code_dep) (unit_code_ids : list code_id)
    (e : expr) : bool :=
  forallb
    (fun binding =>
       match binding with
       | Bind_code id (Code params _ _ _ metadata _) =>
         negb (cm_is_tupled metadata)
         && match
              code_calling_convention_change sol cannot_change code_deps
                unit_code_ids id metadata
            with
            | Not_changing_calling_convention => true
            | Changing_calling_convention params_decisions return_decisions =>
              kept_then_deleted params_decisions
              && forallb is_kept return_decisions
              && Nat.eqb (length return_decisions)
                   (length (unarize (cm_result_arity metadata)))
              && Nat.leb (length params) (length params_decisions)
            end
       | Bind_deleted_code _ | Bind_symbol _ _ => true
       end)
    (unit_code_bindings e).

(* A call of code that changes its calling convention gives one value to
   each parameter, as many arguments as the decisions of the parameters,
   which keep the first and delete the others, and returns as many
   results as the decisions keep, which keep them all. *)
Definition changed_call_ok (F : facts) (sol : solution)
    (cannot_change : node -> bool) (code_deps : finite_map code_dep)
    (unit_code_ids : list code_id) (codes : finite_map code_metadata)
    (ap : apply_expr) : bool :=
  match
    apply_calling_convention_change F sol cannot_change code_deps
      unit_code_ids codes ap
  with
  | Not_changing_calling_convention => true
  | Changing_calling_convention params_decisions return_decisions =>
    forallb is_kept return_decisions
    && Nat.eqb (length (unarize (arity_of_decisions return_decisions)))
         (length (unarize (ap_return_arity ap)))
    && forallb (fun kinds => Nat.eqb (length kinds) 1)
         (unarize_per_parameter (ap_args_arity ap))
    && Nat.eqb (length (ap_args ap))
         (length (unarize_per_parameter (ap_args_arity ap)))
    && Nat.eqb (length params_decisions) (length (ap_args ap))
    && kept_then_deleted params_decisions
  end.

(* A simple that the analysis gives a use, or a constant. *)
Definition simple_used (sol : solution) (s : simple) : bool :=
  match s with
  | Var x => s_has_usage sol (Node_variable x)
  | Symbol sym => s_has_usage sol (Node_symbol sym)
  | Const _ => true
  end.

(* A call that the first rebuild gives the arguments of the unit: of code
   that keeps its calling convention, with every argument kept
   ([FlambdaReaperUnboxingRefinesWithin5Spec.args_kept]); of code that
   changes it, as [changed_call_ok] asks, the arguments it keeps having a
   use. *)
Definition trailing_call_ok (F : facts) (sol : solution)
    (cannot_change : node -> bool) (code_deps : finite_map code_dep)
    (unit_code_ids : list code_id) (codes : finite_map code_metadata)
    (ap : apply_expr) : bool :=
  match
    apply_calling_convention_change F sol cannot_change code_deps
      unit_code_ids codes ap
  with
  | Not_changing_calling_convention => args_kept F sol ap
  | Changing_calling_convention params_decisions _ =>
    changed_call_ok F sol cannot_change code_deps unit_code_ids codes ap
    && forallb (simple_used sol)
         (firstn (length (kept_kinds params_decisions)) (ap_args ap))
  end.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

Definition cc_trailing_within_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (preserve_direct_calls : bool),
    plain_unit e = true ->
    trailing_code_ok (solution_of_tables T)
      (fun n => mem_node n cannot_change) (unit_code_deps flag u e)
      (static_names code_ids_bound e) e
    = true ->
    unit_calls_ok
      (changed_call_ok (traverse_unit flag u e) (solution_of_tables T)
         (fun n => mem_node n cannot_change) (unit_code_deps flag u e)
         (static_names code_ids_bound e) (bound_code_metadata e))
      e
    = true ->
    plain_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag) e
    = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    ∃ r : list (node * node),
      renaming_ok r e = true
      ∧ facts_within_poison (traverse_unit flag u e) T
          (rename_facts r
             (traverse_unit flag u
                (first_rebuild flag u e T cannot_change
                   preserve_direct_calls)))
        = true.

(* In least tables, where the arguments are those of the unit, the
   analysis of the first rebuilt unit, renamed, is within the unit's
   ([FlambdaReaperUnboxingRefinesWithin3Spec.analysis_within]), as
   FlambdaReaperUnboxingRefinesWithin10Spec.v derives it of units whose
   code keeps its calling convention. *)
Definition cc_trailing_analysis_within_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (preserve_direct_calls : bool),
    plain_unit e = true ->
    trailing_code_ok (solution_of_tables T)
      (fun n => mem_node n cannot_change) (unit_code_deps flag u e)
      (static_names code_ids_bound e) e
    = true ->
    unit_calls_ok
      (trailing_call_ok (traverse_unit flag u e) (solution_of_tables T)
         (fun n => mem_node n cannot_change) (unit_code_deps flag u e)
         (static_names code_ids_bound e) (bound_code_metadata e))
      e
    = true ->
    plain_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag) e
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    unit_poison_ok (fun _ => false) (traverse_unit flag u e) T = true ->
    ∃ r : list (node * node),
      renaming_ok r e = true
      ∧ analysis_within (fun _ => false) r
          (traverse_unit flag u
             (first_rebuild flag u e T cannot_change preserve_direct_calls))
          (traverse_unit flag u e) T
        = true.

(* The class with the return continuation of the unit described
   ([calls_unboxing_unit_flow3_ret_nr] of
   FlambdaReaperUnboxingRefinesWithin16Spec.v), with the premises asked
   of the unit only
   (FlambdaReaperUnboxingRefinesWithin17Spec.v), where the first rebuild
   deletes the last parameters of code: no premise on the analysis of the
   first rebuilt unit. *)
Definition cc_trailing_ret_wk_refines_observably_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool) (slots : slot_kinds),
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_field_used_exact (fun _ => false) (traverse_unit flag u e) T
    = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    plain_unit e = true ->
    trailing_code_ok (solution_of_tables T)
      (fun n => mem_node n cannot_change) (unit_code_deps flag u e)
      (static_names code_ids_bound e) e
    = true ->
    unit_calls_ok
      (trailing_call_ok (traverse_unit flag u e) (solution_of_tables T)
         (fun n => mem_node n cannot_change) (unit_code_deps flag u e)
         (static_names code_ids_bound e) (bound_code_metadata e))
      e
    = true ->
    plain_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag) e
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    unit_poison_ok (fun _ => false) (traverse_unit flag u e) T = true ->
    calls_unboxing_unit_flow3_ret_nr nr u (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    well_kinded_unit slots (unit_return u) (unit_exn u) e = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

(* The same with code that never returns, as
   FlambdaReaperNeverReturnsSpec.v reads it
   ([calls_unboxing_unit_never_ret_nr]). *)
Definition cc_trailing_never_ret_wk_refines_observably_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (slots : slot_kinds),
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_field_used_exact (fun _ => false) (traverse_unit flag u e) T
    = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    plain_unit e = true ->
    trailing_code_ok (solution_of_tables T)
      (fun n => mem_node n cannot_change) (unit_code_deps flag u e)
      (static_names code_ids_bound e) e
    = true ->
    unit_calls_ok
      (trailing_call_ok (traverse_unit flag u e) (solution_of_tables T)
         (fun n => mem_node n cannot_change) (unit_code_deps flag u e)
         (static_names code_ids_bound e) (bound_code_metadata e))
      e
    = true ->
    plain_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag) e
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    unit_poison_ok (fun _ => false) (traverse_unit flag u e) T = true ->
    calls_unboxing_unit_never_ret_nr
      (FlambdaReaperNeverReturnsSpec.used_never_returns (solution_of_tables T)
         (unit_code_deps flag u e))
      u (traverse_unit flag u e) T cannot_change (unit_code_deps flag u e)
      dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    well_kinded_unit slots (unit_return u) (unit_exn u) e = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

(* ======================================================================== *)
(* The example                                                              *)
(* ======================================================================== *)

(* The unit of [cc_trailing_param_example_statement], with no code in
   [cannot_change]: code 20 changes its calling convention, deleting its
   second parameter, and the call gives it its first argument. *)
Definition cc_trailing_within_example_statement : Prop :=
  code_calling_convention_change
    (solution_of_tables CcTrailingExample.tables) (fun n => mem_node n [])
    (unit_code_deps Auto FlambdaReaperUnboxing.Examples.interface
       CcTrailingExample.unit_expr)
    (static_names code_ids_bound CcTrailingExample.unit_expr) 20%positive
    (make_code_metadata [Singleton Value; Singleton Value] [Singleton Value])
  = Changing_calling_convention [Keep Value; Delete] [Keep Value]
  ∧ trailing_code_ok (solution_of_tables CcTrailingExample.tables)
      (fun n => mem_node n [])
      (unit_code_deps Auto FlambdaReaperUnboxing.Examples.interface
         CcTrailingExample.unit_expr)
      (static_names code_ids_bound CcTrailingExample.unit_expr)
      CcTrailingExample.unit_expr
    = true
  ∧ unit_calls_ok
      (changed_call_ok CcTrailingExample.facts
         (solution_of_tables CcTrailingExample.tables)
         (fun n => mem_node n [])
         (unit_code_deps Auto FlambdaReaperUnboxing.Examples.interface
            CcTrailingExample.unit_expr)
         (static_names code_ids_bound CcTrailingExample.unit_expr)
         (bound_code_metadata CcTrailingExample.unit_expr))
      CcTrailingExample.unit_expr
    = true
  ∧ ∃ r : list (node * node),
      renaming_ok r CcTrailingExample.unit_expr = true
      ∧ facts_within_poison CcTrailingExample.facts CcTrailingExample.tables
          (rename_facts r
             (traverse_unit Auto FlambdaReaperUnboxing.Examples.interface
                (first_rebuild Auto FlambdaReaperUnboxing.Examples.interface
                   CcTrailingExample.unit_expr CcTrailingExample.tables []
                   true)))
        = true.

(* The same unit refines its rebuilt unit up to observation by
   [cc_trailing_ret_wk_refines_observably_statement]: its call of code 20,
   returning to the return continuation of the unit, gives code 20 its
   first argument only, and nothing is asked of the analysis of the first
   rebuilt unit. *)
Definition cc_trailing_refines_example_statement : Prop :=
  unit_calls_ok
    (trailing_call_ok CcTrailingExample.facts
       (solution_of_tables CcTrailingExample.tables)
       (fun n => mem_node n [])
       (unit_code_deps Auto FlambdaReaperUnboxing.Examples.interface
          CcTrailingExample.unit_expr)
       (static_names code_ids_bound CcTrailingExample.unit_expr)
       (bound_code_metadata CcTrailingExample.unit_expr))
    CcTrailingExample.unit_expr
  = true
  ∧ unit_poison_ok (fun _ => false) CcTrailingExample.facts
      CcTrailingExample.tables
    = true
  ∧ program_refines_observably CcTrailingExample.unit_expr
      (rebuild_unit_unbox_fixed CcTrailingExample.facts
         CcTrailingExample.tables []
         (unit_code_deps Auto FlambdaReaperUnboxing.Examples.interface
            CcTrailingExample.unit_expr)
         [] [] true CcTrailingExample.unit_expr).
