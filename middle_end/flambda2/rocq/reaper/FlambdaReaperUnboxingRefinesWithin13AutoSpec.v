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

(* A call made direct with [Auto]: the facts that the traversal of the
   first rebuilt unit gives the call beyond those of the unit, and the
   renaming of its two fresh nodes under which the unit's tables meet
   them.

   This file is to be reviewed: [auto_widget_facts], [auto_dep_facts],
   [auto_direct_facts], the statements and the example. The proofs are in
   FlambdaReaperUnboxingRefinesWithin13AutoProofs.v, which needs no
   review.

   The class of FlambdaReaperUnboxingRefinesWithin4Spec.v does not let the
   first rebuild make a call of known arity direct with [Auto]
   ([call_kind_kept]): the traversal of the first rebuilt unit then gives
   the call, at [add_apply], two fresh nodes [cif] and [wif], the aliases
   that hold where the callee [n] has any source ([cif] is [n], and the
   widget [a] of the call is [wif]), and an apply dep, whose facts
   ([apply_dep_facts]) alias [wif] to the witness of known arity of the
   code and the [my_closure] of the code to [cif] (propagates on the code
   that holds the call, if any). The traversal of the unit has none of
   them.
   - [add_apply_auto_facts_statement]: those are the facts
     [auto_direct_facts] of the call: the two of [auto_widget_facts] at
     [add_apply], and the two of [auto_dep_facts] of its apply dep, where
     the unit has the code dep of the code.
   - [auto_direct_within_statement]: in least tables of the unit's facts,
     where the callee [n] has a use and no any source, and has among its
     sources a closure [x] that holds the witness of known arity of the
     code at its field of known arity, and whose closure dep propagates it
     to the [my_closure] of the code, which has any usage, the facts
     [auto_direct_facts] with [x] for [cif] and the widget [a] for [wif]
     pass [facts_poison_ok]: the aliases on any source ask nothing, and
     the tables alias [a] to the witness of the code (through the field of
     known arity of the sources of the callee) and the [my_closure] of the
     code to [x].
   - [auto_direct_within_example_statement]: the unit of
     [auto_direct_example_statement] of
     FlambdaReaperUnboxingRefinesWithin10Spec.v meets those premises with
     the callee [x14], its closure [x13] and the widget [m 11]; the
     traversal of its first rebuilt unit gives the call the facts of
     [auto_direct_facts] with the fresh nodes [m 12] and [m 13], which the
     renaming of that statement takes to [x13] and [m 11].

   The relation of the two runs of
   FlambdaReaperUnboxingRefinesWithin10RebuiltProofs.v does not take such
   a call: its renaming takes each node that the traversal of the first
   rebuilt unit makes to one that the traversal of the unit makes at the
   same place ([vals_made]), its facts are those of the unit or poison,
   and its apply deps those of the unit; here two nodes have no such
   counterpart ([x] is a variable), and the four facts and the apply dep
   are not the unit's. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaWellFormedSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperRebuild FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaReaperLeast FlambdaReaperLeastSpec
  FlambdaReaperUnboxingRefinesWithinSpec
  FlambdaReaperUnboxingRefinesWithin2Spec
  FlambdaReaperUnboxingRefinesWithin3Spec
  FlambdaReaperUnboxingRefinesWithin10Spec.
Import ListNotations.

(* ======================================================================== *)
(* The facts of a call made direct                                          *)
(* ======================================================================== *)

(* The aliases that [add_apply] with [Auto] gives a call off [n] whose
   widget is [a], with the fresh nodes [cif] and [wif]: [cif] is [n] and
   [a] is [wif] where [n] has any source. *)
Definition auto_widget_facts (n a cif wif : node) : list fact :=
  [Fact_alias_if_any_source n cif n; Fact_alias_if_any_source n a wif].

(* The facts of the apply dep of the call, of code whose witness of known
   arity is [wit] and whose [my_closure] is [mc], for a call in the code
   [caller] or at the top ([apply_dep_facts] where the unit has the code
   dep): [wif] is [wit], and [mc] is [cif]. *)
Definition auto_dep_facts (caller : option code_id) (cif wif wit mc : node)
    : list fact :=
  [alias_for_caller caller wit wif; alias_for_caller caller cif mc].

Definition auto_direct_facts (caller : option code_id)
    (n a cif wif wit mc : node) : list fact :=
  auto_widget_facts n a cif wif ++ auto_dep_facts caller cif wif wit mc.

(* [add_apply] with [Auto] makes the two fresh nodes, adds the first two
   facts and an apply dep, whose facts are the others. *)
Definition add_apply_auto_facts_statement : Prop :=
  ∀ (env : traverse_env) (id : code_id) (n a : node) (ac : acc)
    (code_deps : finite_map code_dep) (cd : code_dep),
    lookup id code_deps = Some cd ->
    acc_facts (add_apply env id n a true ac)
    = auto_widget_facts n a (Node_made (acc_next ac))
        (Node_made (Pos.succ (acc_next ac)))
      ++ acc_facts ac
    ∧ ∃ d : apply_dep,
        acc_apply_deps (add_apply env id n a true ac)
        = d :: acc_apply_deps ac
        ∧ apply_dep_facts code_deps d
          = auto_dep_facts (env_current_code_id env)
              (Node_made (acc_next ac)) (Node_made (Pos.succ (acc_next ac)))
              (cd_known_arity_call_witness cd) (cd_my_closure cd).

(* In least tables of the unit's facts, where the callee [n] of a call
   whose widget is [a] has a use and no any source, and has among its
   sources a closure [x] that holds the witness [wit] of known arity of
   the code [id] at its field of known arity, and whose closure dep
   propagates it to the [my_closure] [mc] of the code, which has any
   usage: the facts of the call made direct with [x] for [cif] and [a] for
   [wif] are within the unit's tables up to poison. *)
Definition auto_direct_within_statement : Prop :=
  ∀ (F : facts) (T : tables) (caller : option code_id) (id : code_id)
    (n a x wit mc : node),
    least_solution (fun _ => false) F T ->
    In (a, Field_call_witness Known_arity_code_pointer, n) (f_accessor F) ->
    s_any_source (solution_of_tables T) n = false ->
    s_has_usage (solution_of_tables T) n = true ->
    s_sources (solution_of_tables T) n x = true ->
    In (x, Field_call_witness Known_arity_code_pointer, wit)
      (f_constructor F) ->
    In (Node_code_id id, mc, x) (f_propagate F) ->
    s_any_usage (solution_of_tables T) (Node_code_id id) = true ->
    facts_poison_ok (fun _ => false) F T
      (facts_of_list (auto_direct_facts caller n a x a wit mc))
    = true.

(* ======================================================================== *)
(* Example                                                                  *)
(* ======================================================================== *)

(* The unit of [auto_direct_example_statement] of
   FlambdaReaperUnboxingRefinesWithin10Spec.v: its call off [x14], whose
   widget is [m 11], is made direct by the first rebuild. The unit meets
   the premises of [auto_direct_within_statement] with the closure [x13]
   of code 20, whose witness of known arity is [m 7] and whose
   [my_closure] is [m 5]; the traversal of the first rebuilt unit gives
   the call the facts [auto_direct_facts] with the fresh nodes [m 12] and
   [m 13], which the renaming of that statement takes to [x13] and to
   [m 11]. *)
Definition auto_direct_within_example_statement : Prop :=
  let S := solution_of_tables AutoDirectExample.tables in
  let x13 := Node_variable 13%positive in
  let x14 := Node_variable 14%positive in
  let m := fun k => Node_made k in
  inb node_field_node_eq_dec
    (m 11%positive, Field_call_witness Known_arity_code_pointer, x14)
    (f_accessor AutoDirectExample.facts)
  = true
  ∧ s_any_source S x14 = false
  ∧ s_has_usage S x14 = true
  ∧ s_sources S x14 x13 = true
  ∧ inb node_field_node_eq_dec
      (x13, Field_call_witness Known_arity_code_pointer, m 7%positive)
      (f_constructor AutoDirectExample.facts)
    = true
  ∧ inb node_triple_eq_dec (Node_code_id 20%positive, m 5%positive, x13)
      (f_propagate AutoDirectExample.facts)
    = true
  ∧ s_any_usage S (Node_code_id 20%positive) = true
  ∧ inb node_triple_eq_dec (x14, m 12%positive, x14)
      (f_alias_if_any_source AutoDirectExample.facts1)
    = true
  ∧ inb node_triple_eq_dec (x14, m 11%positive, m 13%positive)
      (f_alias_if_any_source AutoDirectExample.facts1)
    = true
  ∧ mem_pair (m 13%positive) (m 7%positive)
      (f_alias AutoDirectExample.facts1)
    = true
  ∧ mem_pair (m 5%positive) (m 12%positive)
      (f_alias AutoDirectExample.facts1)
    = true
  ∧ renamed AutoDirectExample.renaming (m 12%positive) = x13
  ∧ renamed AutoDirectExample.renaming (m 13%positive) = m 11%positive.
