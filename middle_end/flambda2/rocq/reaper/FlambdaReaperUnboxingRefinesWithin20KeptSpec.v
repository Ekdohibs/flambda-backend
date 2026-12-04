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

(* The steps of the relation of the two runs at a parameter deleted before
   a kept one, for the witness of known arity of the code and for a call
   of the code: the facts of the first run, moved by the kept positions,
   are those of the unit.

   This file is to be reviewed: the statements. The proofs are in
   FlambdaReaperUnboxingRefinesWithin20KeptProofs.v, which needs no
   review.

   Where the first rebuild deletes the parameters of code that a mask
   [mask] says deleted ([filter_kept mask]), wherever they are, the code
   of the first rebuilt unit has the kept parameters, in order, and a
   call of it the kept arguments. The witness of known arity of the code
   takes its [j]-th parameter at position [j] in the run of the first
   rebuilt unit, and the parameter at position [kept_positions] of [j] in
   the run of the unit; so does the witness of a call of the code with its
   arguments. The relation moves the facts of the first run by a position
   map ([moved_fact] of FlambdaReaperUnboxingRefinesWithin20FrameSpec.v)
   before renaming them; with the map of the witness the kept positions,
   the parameter facts of the one and the argument facts of the other,
   moved and renamed, are facts of the unit. The facts added are read off
   the accumulator with no facts ([facts_cleared]), as the frame lemma
   allows.

   - [kept_positions_nth_statement]: the [i]-th element kept by [mask] is
     at the position that [kept_positions mask] gives [i].
   - [masked_witness_params_statement]: a parameter fact that
     [create_known_arity_call_witness] adds in the first run (parameters
     [ps1], which the renaming [rn] takes to those that [mask] keeps of
     [ps]; its witness, the first node it makes, taken to that of the
     unit; the position map of that witness the kept positions), moved
     and renamed, is one that it adds in the run of the unit.
   - [masked_widget_args_statement]: an argument fact that
     [make_known_arity_apply_widget] adds for a call of the first rebuilt
     unit (the arguments that [mask] keeps of those of the call of the
     unit, which the renaming leaves as they are), moved and renamed, is
     one that it adds for the call of the unit.
   - [interior_param_example_statement] ([InteriorExample]): code 20 of
     three parameters, the middle one with no use, bound to [x13] and
     called directly, returning to the return continuation of the unit.
     With the least tables, the table [cannot_change] that the compiler
     derives is empty, the first rebuild deletes the middle parameter
     (the arity of the code it gives keeps an empty product in its
     place), the facts of the first rebuilt unit, moved by
     [cc_position_map] and renamed by [shift] (the nodes made from [m 7]
     on, to the next), are within the unit's, and the unit refines its
     rebuilt unit up to observation, by
     [cc_positions_auto_ret_wk_refines_observably_statement] of
     FlambdaReaperUnboxingRefinesWithin17Spec.v: a deletion between two
     kept parameters is in the class. *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaPrimitiveModel FlambdaValueSpec FlambdaSemanticsSpec
  FlambdaReaperGraphSpec FlambdaReaperRebuildSpec
  FlambdaReaperTraversal FlambdaReaperSolution FlambdaReaperRebuild
  FlambdaReaperCallingConventions FlambdaReaperUnboxing FlambdaReaperLeast
  FlambdaReaperLeastSpec FlambdaUnusedStaticsSpec
  FlambdaReaperUnboxingRefinesSpec FlambdaReaperUnboxingRefinesCallsSpec
  FlambdaReaperUnboxingRefinesReachSpec
  FlambdaReaperUnboxingRefinesWithin2Spec
  FlambdaReaperUnboxingRefinesWithin9Spec
  FlambdaReaperUnboxingRefinesWithin14Spec
  FlambdaReaperUnboxingRefinesWithin15Spec
  FlambdaReaperUnboxingRefinesWithin20FrameSpec.
Import ListNotations.

Definition kept_positions_nth_statement : Prop :=
  ∀ (mask : list bool) (l : list node) (i : nat) (y : node),
    length mask = length l ->
    nth_error (filter_kept mask l) i = Some y ->
    ∃ m : nat,
      find (fun p => Nat.eqb (fst p) i) (kept_positions mask) = Some (i, m)
      ∧ nth_error l m = Some y.

Definition masked_witness_params_statement : Prop :=
  ∀ (id : code_id) (mask : list bool) (ps1 ps rs1 rs : list node)
    (exn1 exn : node) (a1 a : acc) (rn : node -> node) (pm : position_map)
    (w b : node) (i : nat) (p : node),
    length mask = length ps ->
    map rn ps1 = filter_kept mask ps ->
    rn (Node_made (acc_next a1)) = Node_made (acc_next a) ->
    find (fun q => node_eqb (fst q) (Node_made (acc_next a1))) pm
    = Some (w, kept_positions mask) ->
    Fact_parameter b i p
    ∈ acc_facts
        (snd (create_known_arity_call_witness id ps1 rs1 exn1
                (facts_cleared a1))) ->
    Fact_parameter (rn b) (moved pm b i) (rn p)
    ∈ acc_facts (snd (create_known_arity_call_witness id ps rs exn a)).

Definition masked_widget_args_statement : Prop :=
  ∀ (env : traverse_env) (mask : list bool) (ap1 ap : apply_expr)
    (rs1 rs : list node) (exn1 exn : node) (a1 a : acc)
    (rn : node -> node) (pm : position_map) (w s : node) (i : nat)
    (b : node),
    length mask = length (ap_args ap) ->
    ap_args ap1 = filter_kept mask (ap_args ap) ->
    (∀ x : simple,
       x ∈ ap_args ap -> rn (node_of_simple x) = node_of_simple x) ->
    rn (Node_made (acc_next a1)) = Node_made (acc_next a) ->
    find (fun q => node_eqb (fst q) (Node_made (acc_next a1))) pm
    = Some (w, kept_positions mask) ->
    Fact_argument s i b
    ∈ acc_facts
        (snd (make_known_arity_apply_widget env ap1 rs1 exn1
                (facts_cleared a1))) ->
    Fact_argument (rn s) (moved pm b i) (rn b)
    ∈ acc_facts (snd (make_known_arity_apply_widget env ap rs exn a)).


(* ======================================================================== *)
(* A deletion between two kept parameters                                  *)
(* ======================================================================== *)

Module InteriorExample.

Import FlambdaReaperUnboxing.Examples.
Local Open Scope positive_scope.

(* Code 20 of parameters [x30], [x31] and [x32], returning a block of
   [x30] and [x32]: [x31] has no use. *)
Definition code20 : code :=
  Code [30; 31; 32] 34 6 7
    (make_code_metadata [Singleton Value; Singleton Value; Singleton Value]
       [Singleton Value])
    (Let 33 Value
       (Prim (Variadic (Make_block (Block_kind_values 0))) [Var 30; Var 32])
       (return_to 6 [Var 33])).

Definition call : apply_expr :=
  {| ap_callee := Var 13; ap_call_kind := Direct 20;
     ap_args := [Var 15; Var 16; Var 17];
     ap_continuation := 1; ap_exn_continuation := 2;
     ap_exn_extra_args := [];
     ap_args_arity := [Singleton Value; Singleton Value; Singleton Value];
     ap_return_arity := [Singleton Value] |}.

Definition unit_expr : expr :=
  Let_static [Bind_code 20 code20]
    (Let 13 Value (Closure_of_set 40 [(40, 20)] [])
       (Let 17 Value (Prim (Variadic (Make_block (Block_kind_values 0))) [])
          (Let 16 Value
             (Prim (Variadic (Make_block (Block_kind_values 0))) [])
             (Let 15 Value
                (Prim (Variadic (Make_block (Block_kind_values 0))) [])
                (Apply call))))).

Definition tables : FlambdaReaperGraphSpec.tables :=
  match compute_least no_local (traverse_unit Auto interface unit_expr) 80
  with
  | Some T => T
  | None => empty_tables
  end.

(* Each made node from [m 7] on to the next one. *)
Definition shift : list (node * node) :=
  map (fun k => (Node_made k, Node_made (Pos.succ k)))
    [7; 8; 9; 10; 11; 12; 13; 14; 15; 16; 17; 18; 19; 20; 21; 22; 23; 24;
     25; 26; 27; 28; 29; 30].

(* The arity of code 20 in the first rebuilt unit. *)
Definition rebuilt_arity : option arity :=
  option_map cm_params_arity
    (lookup 20
       (bound_code_metadata
          (first_rebuild Auto interface unit_expr tables [] true))).

End InteriorExample.

Definition interior_param_example_statement : Prop :=
  let e := InteriorExample.unit_expr in
  let F := traverse_unit Auto FlambdaReaperUnboxing.Examples.interface e in
  let T := InteriorExample.tables in
  derive_cannot_change F T = []
  ∧ InteriorExample.rebuilt_arity
    = Some [Unboxed_product [Singleton Value]; Unboxed_product [];
            Unboxed_product [Singleton Value]]
  ∧ least_solution (fun _ => false) F T
  ∧ analysis_within_read (fun _ => false) InteriorExample.shift
      (move_positions
         (cc_position_map Auto FlambdaReaperUnboxing.Examples.interface e T
            [] true InteriorExample.shift)
         (traverse_unit Auto FlambdaReaperUnboxing.Examples.interface
            (first_rebuild Auto FlambdaReaperUnboxing.Examples.interface e T
               [] true)))
      F T
    = true
  ∧ program_refines_observably e
      (rebuild_unit_unbox_fixed F T []
         (unit_code_deps Auto FlambdaReaperUnboxing.Examples.interface e)
         [] [] true e).
