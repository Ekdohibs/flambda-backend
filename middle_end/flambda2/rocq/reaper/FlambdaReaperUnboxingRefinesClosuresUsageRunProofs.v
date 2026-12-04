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

(* The proofs of FlambdaReaperUnboxingRefinesClosuresUsageRunSpec.v.
   Nothing here needs review.

   The run of FlambdaReaperFlowProofs.v ([WithLocal.run_flow_invariant],
   set up as FlambdaReaperUnboxingRefinesReachProofs.run_flows_called
   does) gives, at each state, the facts of the expression to run, in
   code that is used ([run_at]). At a call of [f] they read a call
   witness off [f] and the code id off it into a node with any usage,
   the witness aliased to the node read off [f]; a closed table gives
   that node, then [f], a usage, and [usages f f] where [f] has no any
   usage ([run_callee_used]). The closure that [f] holds is at an
   allocation that may come to [f]
   (FlambdaReaperUnboxingRefinesReach2Proofs.closure_alloc), which then
   has [f] among its usages or has any usage, and whose closure dep gives
   its witness of known arity ([run_closure_usage]). A partial
   application is at the allocation that the last call of its chain
   returns, whose witness of unknown arity names the code
   (FlambdaReaperUnboxingRefinesReach2Proofs.chain_reach;
   [run_partial_usage]). *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaMapProofs FlambdaValueSpec FlambdaSemanticsSpec
  FlambdaSemanticsProofs
  FlambdaWellFormedSpec FlambdaBindersSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperFlowSpec FlambdaReaperSolutionSpec FlambdaReaperSolutionProofs
  FlambdaReaperLocalFields FlambdaReaperLocalFieldsSpec
  FlambdaReaperUnboxingRefinesClosuresUsageRunSpec.
From OxCamlFlambda2 Require FlambdaReaperFlowProofs
  FlambdaReaperLocalFieldsProofs FlambdaReaperUnboxingRefinesReach2Proofs
  FlambdaReaperUnboxingRefinesClosuresUsageSpec.
Import ListNotations.
Import FlambdaReaperFlowProofs.

(* Abbreviations of the names this file uses from other modules. *)
Module R2P.
  Import FlambdaReaperUnboxingRefinesReach2Proofs.
  Abbreviation run_flows_called2 := run_flows_called2 (only parsing).
  Abbreviation closure_alloc := closure_alloc (only parsing).
  Abbreviation chain_reach := chain_reach (only parsing).
End R2P.

(* The run of a unit at a state: the facts of the expression to run are in
   the graph, in used code, and its values flow. *)
Lemma run_at (flag : reaper_preserve_direct_calls)
    (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (n : nat) (s : state) :
  is_local_slots_only is_local ->
  in_heap_fragment e = true ->
  closed is_local (graph_of_facts (traverse_unit flag u e))
    (solution_of_tables T) ->
  local_reads_used is_local (graph_of_facts (traverse_unit flag u e))
    (solution_of_tables T) ->
  run n (State e [] [] empty_static_env empty_heap no_reads) = Step s ->
  let G := graph_of_facts (traverse_unit flag u e) in
  let sol := solution_of_tables T in
  ∃ (noted : symbol -> Prop) (deps : closure_dep -> Prop)
    (cds : finite_map code_dep) (located : location -> option node)
    (ctx : option code_id) (ce : finite_map (list node)),
    (∀ (id : code_id) (cd : code_dep),
       lookup id cds = Some cd -> known_witness_edges G id cd)
    ∧ expr_edges G noted deps cds (unit_kept e) (unit_codes e)
        (static_names symbols_of_binding e) True True ctx ce (state_expr s)
    ∧ live sol ctx
    ∧ env_flows G sol (unit_kept e) (called_by G cds) located (state_vars s)
    ∧ statics_flow G sol (unit_kept e) (called_by G cds) located
        (state_statics s).
Proof.
  intros Hlocal Hfrag Hc Hlrs Hrun G sol.
  destruct (traverse_unit_facts_heap flag u e True Hfrag (or_introl I))
    as (noted & deps & cds & He0 & Hconsts & Himported & _ & Hdeps & Hnd
        & Hkeys).
  pose proof (static_names_edges G noted deps cds (unit_kept e)
                (unit_codes e) (static_names symbols_of_binding e)
                True True) as [Hnames _].
  destruct (Hnames e None (unit_conts u) He0) as [Hsym_names Hcode_names].
  assert (Hcds : ∀ (id : code_id) (cd : code_dep),
            lookup id cds = Some cd -> known_witness_edges G id cd).
  { intros id cd Hl.
    assert (Hid : id ∈ static_names code_ids_of_binding e).
    { apply Hkeys. apply (in_map fst (cds) (id, cd)).
      exact (lookup_in _ _ _ Hl). }
    destruct (Hcode_names id Hid) as (c & _ & Hcode).
    destruct c as [params mc ret exn metadata body].
    destruct Hcode as (cd' & Hin' & Hw & _).
    rewrite (lookup_nodup_in _ _ _ Hnd Hin') in Hl. injection Hl as <-.
    exact Hw. }
  assert (Hunit_syms : ∀ s : symbol,
            among s (static_names symbols_of_binding e) = true ->
            may_come_from sol (Node_symbol s) (Node_symbol s)).
  { intros s0 Hs. apply among_In in Hs.
    destruct (Hsym_names s0 Hs) as (const & Hb).
    destruct const as [ | slot syms decls vs | t fields | | | ];
      simpl in Hb; try contradiction.
    - destruct Hb as (Hslot & Hdep & _). unfold is_bound in Hslot.
      destruct (lookup slot decls) as [id | ] eqn:Hl; [ | discriminate Hslot ].
      exact (called_alloc is_local G sol cds Hc Hcds _ _
               (Hdeps _ (Hdep id eq_refl))).
    - destruct Hb as (_ & His & _).
      exact (alloc_self is_local G sol Hc _ _ _ His
               (as_hs _ _ _ Hc _ (any_source_input _ _ _ Hc _ Hconsts))).
    - exact (boxed_self is_local G sol Hc Hconsts _ _ Hb).
    - exact (any_source_self is_local G sol Hc _
               (alias_consts_any_source is_local G sol Hc Hconsts _ Hb)).
    - destruct elements as [ | element elements ].
      + exact (any_source_self is_local G sol Hc _
                 (alias_consts_any_source is_local G sol Hc Hconsts _ Hb)).
      + destruct Hb as (_ & His & _).
        exact (alloc_self is_local G sol Hc _ _ _ His
                 (as_hs _ _ _ Hc _ (any_source_input _ _ _ Hc _ Hconsts))).
  }
  assert (Hsyms : ∀ s : symbol,
            noted s -> may_come_from sol (Node_symbol s) (Node_symbol s)).
  { intros s0 Hs.
    destruct (among s0 (static_names symbols_of_binding e)) eqn:Hunit;
      [ exact (Hunit_syms s0 Hunit) | ].
    apply (may_come_from_self is_local G sol _ Hc).
    exact (any_source_input _ _ _ Hc _ (Himported s0 Hs Hunit)). }
  destruct (located_exists n (State e [] [] empty_static_env empty_heap
                                no_reads))
    as (located & Hloc).
  pose proof (WithLocal.run_flow_invariant is_local G sol noted deps cds
                (unit_kept e) (unit_codes e) (static_names symbols_of_binding e)
                u True located True Hc Hlocal Hconsts Hsyms Hunit_syms Hdeps
                Hnd Hcds (fun _ => Hlrs) n _ Hloc
                (WithLocal.initial_flow_invariant G sol noted deps cds
                   (unit_kept e) (unit_codes e)
                   (static_names symbols_of_binding e) u True located True e
                   He0)
                ltac:(apply initial_heap_ok))
    as Hinv.
  rewrite Hrun in Hinv. destruct Hinv as [Hinv _].
  destruct Hinv as (ctx & ce & Hedges & Hlive & _ & Hvars & _ & Hst & _).
  exists noted, deps, cds, located, ctx, ce. auto.
Qed.

Lemma run_callee_used_sol (flag : reaper_preserve_direct_calls)
    (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (n : nat) (s : state) (ap : apply_expr) (f : variable) :
  is_local_slots_only is_local ->
  in_heap_fragment e = true ->
  closed is_local (graph_of_facts (traverse_unit flag u e))
    (solution_of_tables T) ->
  local_reads_used is_local (graph_of_facts (traverse_unit flag u e))
    (solution_of_tables T) ->
  run n (State e [] [] empty_static_env empty_heap no_reads) = Step s ->
  state_expr s = Apply ap -> ap_callee ap = Var f ->
  s_has_usage (solution_of_tables T) (Node_variable f) = true
  ∧ (s_usages (solution_of_tables T) (Node_variable f) (Node_variable f)
     = true
     ∨ s_any_usage (solution_of_tables T) (Node_variable f) = true).
Proof.
  intros Hlocal Hfrag Hc Hlrs Hrun Hap Hf.
  destruct (run_at flag is_local u e T n s Hlocal Hfrag Hc Hlrs Hrun)
    as (noted & deps & cds & located & ctx & ce & _ & Hedges & Hlive & _).
  set (G := graph_of_facts (traverse_unit flag u e)) in *.
  set (sol := solution_of_tables T) in *.
  rewrite Hap in Hedges. cbn [expr_edges] in Hedges.
  unfold apply_edges in Hedges.
  destruct Hedges as (_ & _ & _ & returns & exn & _ & _ & Hcall).
  assert (Hchain :
    ∃ (k : closure_entry_point) (w apply_node called_node : node),
      g_accessor G apply_node (Field_call_witness k)
        (node_of_simple (ap_callee ap))
      ∧ g_accessor G called_node Field_code_id_of_call_witness w
      ∧ g_any_usage G called_node
      ∧ cond_alias_edge G ctx w apply_node).
  { unfold call_edges in Hcall.
    destruct (ap_call_kind ap).
    - destruct Hcall as (w & apply_node & called_node & _ & _ & _ & Hcode
                         & Hau & Hcond & Hacc).
      exists Known_arity_code_pointer, w, apply_node, called_node. auto.
    - destruct Hcall as (ws & apply_node & called_node & Hlen & Hch & Hau
                         & Hhd & Hacc).
      destruct ws as [ | w ws].
      + exfalso. unfold call_groups, at_least_one_group in Hlen.
        destruct (group_by_parameter _ _); discriminate Hlen.
      + destruct (call_groups ap) as [ | g gs]; [ discriminate Hlen | ].
        cbn [combine caller_chain_edges] in Hch.
        destruct Hch as (_ & _ & Hcode & _).
        exists Unknown_arity_code_pointer, w, apply_node, called_node.
        split; [ exact Hacc | split; [ exact Hcode | ] ].
        split; [ exact Hau | exact (Hhd w eq_refl) ].
    - destruct Hcall as (w & apply_node & called_node & _ & _ & _ & Hcode
                         & Hau & Hcond & Hacc).
      exists Known_arity_code_pointer, w, apply_node, called_node. auto. }
  destruct Hchain as (k & w & apply_node & called_node & Hacc & Hcode & Hau
                      & Hcond).
  rewrite Hf in Hacc. cbn [node_of_simple] in Hacc.
  pose proof (any_usage_input _ _ _ Hc _ Hau) as Hau'.
  pose proof (has_usage_any _ _ _ Hc _ Hau') as Hhu1.
  pose proof (has_usage_accessor _ _ _ Hc _ _ _ Hhu1 Hcode) as Hhuw.
  assert (Hal : s_alias sol w apply_node = true).
  { destruct ctx as [id | ]; cbn in Hcond, Hlive.
    - exact (alias_propagate _ _ _ Hc _ _ _ Hlive Hcond).
    - exact (alias_input _ _ _ Hc _ _ Hcond). }
  pose proof (has_usage_alias _ _ _ Hc _ _ Hhuw Hal) as Hhua.
  pose proof (has_usage_accessor _ _ _ Hc _ _ _ Hhua Hacc) as Hhuf.
  split; [ exact Hhuf | ].
  destruct (s_any_usage sol (Node_variable f)) eqn:E;
    [ right; reflexivity | left ].
  exact (usages_accessor _ _ _ Hc _ _ _ Hacc E).
Qed.

Lemma run_closure_usage_sol (flag : reaper_preserve_direct_calls)
    (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (n : nat) (s : state) (ap : apply_expr) (f : variable) (v : value)
    (id : code_id) (slots : list (value_slot * value)) :
  is_local_slots_only is_local ->
  in_heap_fragment e = true ->
  closed is_local (graph_of_facts (traverse_unit flag u e))
    (solution_of_tables T) ->
  local_reads_used is_local (graph_of_facts (traverse_unit flag u e))
    (solution_of_tables T) ->
  run n (State e [] [] empty_static_env empty_heap no_reads) = Step s ->
  state_expr s = Apply ap -> ap_callee ap = Var f ->
  lookup f (state_vars s) = Some v ->
  closure_of (state_statics s) v = Some (id, slots) ->
  usage_code_known (traverse_unit flag u e) T (Node_variable f) id = true.
Proof.
  intros Hlocal Hfrag Hc Hlrs Hrun Hap Hf Hv Hclo.
  destruct (run_callee_used_sol flag is_local u e T n s ap f Hlocal Hfrag Hc
              Hlrs Hrun Hap Hf) as [Hhu Huf].
  destruct (run_at flag is_local u e T n s Hlocal Hfrag Hc Hlrs Hrun)
    as (noted & deps & cds & located & ctx & ce & Hcds & _ & _ & Hvars
        & Hst).
  set (G := graph_of_facts (traverse_unit flag u e)) in *.
  set (sol := solution_of_tables T) in *.
  destruct (R2P.closure_alloc G sol
              (unit_kept e) (called_by G cds) located (state_statics s) v
              (Node_variable f) id slots Hst (Hvars f v Hv) Hclo)
    as (a & Hmc & Hcalled).
  destruct Hmc as (_ & _ & _ & Hmau & Hmus).
  assert (Ha : s_usages sol a (Node_variable f) = true
               ∨ s_any_usage sol a = true).
  { destruct Huf as [Huf | Huf];
      [ exact (Hmus Hhu _ Huf) | right; exact (Hmau Huf) ]. }
  unfold called_by, closure_dep_facts in Hcalled. cbn in Hcalled.
  unfold usage_code_known. apply existsb_exists.
  destruct (lookup id cds) as [cd | ] eqn:Hcd.
  - destruct Hcalled as (_ & Hkw & _).
    exists (a, Field_call_witness Known_arity_code_pointer,
            cd_known_arity_call_witness cd).
    split; [ exact Hkw | ].
    rewrite field_eqb_refl. cbn [andb].
    destruct (Hcds id cd Hcd) as (_ & _ & _ & Hcode & _).
    apply andb_true_iff. split.
    + apply orb_true_iff. exact Ha.
    + apply orb_true_iff. right. apply existsb_exists.
      exists (cd_known_arity_call_witness cd, Field_code_id_of_call_witness,
              Node_code_id id).
      split; [ exact Hcode | ].
      rewrite !node_eqb_refl, field_eqb_refl. reflexivity.
  - destruct Hcalled as (w & Hany & Hkw).
    exists (a, Field_call_witness Known_arity_code_pointer, w).
    split; [ exact Hkw | ].
    rewrite field_eqb_refl. cbn [andb].
    apply andb_true_iff. split.
    + apply orb_true_iff. exact Ha.
    + apply orb_true_iff. left.
      exact (any_source_input _ _ _ Hc _ Hany).
Qed.

Lemma run_partial_usage_sol (flag : reaper_preserve_direct_calls)
    (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (n : nat) (s : state) (ap : apply_expr) (f : variable) (cl : value)
    (applied : list value) (aa : arity) (id : code_id)
    (slots : list (value_slot * value)) :
  is_local_slots_only is_local ->
  in_heap_fragment e = true ->
  closed is_local (graph_of_facts (traverse_unit flag u e))
    (solution_of_tables T) ->
  local_reads_used is_local (graph_of_facts (traverse_unit flag u e))
    (solution_of_tables T) ->
  run n (State e [] [] empty_static_env empty_heap no_reads) = Step s ->
  state_expr s = Apply ap -> ap_callee ap = Var f ->
  lookup f (state_vars s) = Some (Value_partial_application cl applied aa) ->
  closure_of (state_statics s) cl = Some (id, slots) ->
  FlambdaReaperUnboxingRefinesClosuresUsageSpec.usage_code
    (traverse_unit flag u e) T false (Node_variable f) id = true.
Proof.
  intros Hlocal Hfrag Hc Hlrs Hrun Hap Hf Hv Hclo.
  destruct (run_callee_used_sol flag is_local u e T n s ap f Hlocal Hfrag Hc
              Hlrs Hrun Hap Hf) as [Hhu Huf].
  destruct (R2P.run_flows_called2 flag is_local u e T n Hlocal Hfrag Hc Hlrs)
    as (located & cds & Hcds & Hnd & Hflows).
  rewrite Hrun in Hflows.
  destruct Hflows as ((Hvars & _ & Hst & _) & Hchains & Hpas).
  set (G := graph_of_facts (traverse_unit flag u e)) in *.
  set (sol := solution_of_tables T) in *.
  pose proof (Hvars f _ Hv) as Hfl.
  pose proof (Hpas f _ Hv) as Hpa.
  set (S := state_statics s) in *.
  destruct Hpa as (Hun & _ & _).
  destruct Hun as (id' & slots' & c & Hclo' & Hc' & Hlt & Htup).
  rewrite Hclo in Hclo'. injection Hclo' as <- <-.
  destruct (Hchains id c Hc' Htup) as (cd & Hin & Hlenw & Hch).
  pose proof (lookup_nodup_in _ _ _ Hnd Hin) as Hcd.
  cbn [flows] in Hfl.
  destruct Hfl as (m & ws & Hflcl & Hlen & Hchain & _ & Hend & _).
  destruct (R2P.closure_alloc G sol (unit_kept e) _ located S cl m id slots
              Hst Hflcl Hclo)
    as (a & Ham & Hcalled).
  unfold called_by, closure_dep_facts in Hcalled. cbn in Hcalled.
  rewrite Hcd in Hcalled. destruct Hcalled as (_ & _ & Hunk).
  pose proof (Hcds id cd Hcd) as (_ & _ & _ & _ & Hany).
  assert (Hhs : s_has_source sol (Node_code_id id) = true)
    by exact (as_hs _ _ _ Hc _ (any_source_input _ _ _ Hc _ Hany)).
  assert (Hne : code_params_arity c <> [])
    by (intros E; rewrite E in Hlt; cbn [length] in Hlt; lia).
  remember (at_least_one_group
              (group_by_parameter (code_params_arity c) (cd_params cd)))
    as groups eqn:Hgroups.
  assert (Hglen : length groups = length (code_params_arity c)).
  { rewrite Hgroups, (group_by_parameter_groups _ _ Hne).
    rewrite length_group_by_sizes, length_arity_sizes. reflexivity. }
  destruct (cd_unknown_arity_call_witnesses cd) as [ | w0 wrest] eqn:Hws.
  { exfalso. cbn [length] in Hlenw. rewrite Hglen in Hlenw.
    destruct (code_params_arity c); [ exact (Hne eq_refl) | ].
    discriminate Hlenw. }
  destruct groups as [ | g0 grest].
  { exfalso. cbn [length] in Hglen. destruct (code_params_arity c);
      [ exact (Hne eq_refl) | discriminate Hglen ]. }
  destruct (R2P.chain_reach is_local G sol id (cd_return cd) (cd_exn cd)
              (combine (g0 :: grest) (w0 :: wrest)) Hc Hch Hhs ws
              (fun y => may_come_from sol y m) 0 a w0 g0 Hchain Ham
              (Hunk w0 eq_refl) eq_refl)
    as (y' & W' & first' & Hy' & Hcons' & Hnth).
  { rewrite length_combine, Hlenw, Nat.min_id. cbn [Nat.add].
    rewrite Hlen. rewrite <- Hglen in Hlt. exact Hlt. }
  destruct (code_chain_nth G _ _ _ _ _ _ _ Hch Hnth) as (_ & Hcode' & _).
  destruct (Hend y' Hy') as (_ & _ & _ & Hmau & Hmus).
  assert (Ha : s_usages sol y' (Node_variable f) = true
               ∨ s_any_usage sol y' = true).
  { destruct Huf as [Huf | Huf];
      [ exact (Hmus Hhu _ Huf) | right; exact (Hmau Huf) ]. }
  unfold FlambdaReaperUnboxingRefinesClosuresUsageSpec.usage_code.
  apply existsb_exists.
  exists (y', Field_call_witness Unknown_arity_code_pointer, W').
  split; [ exact Hcons' | ].
  rewrite field_eqb_refl. cbn [andb].
  apply andb_true_iff. split; [ apply orb_true_iff; exact Ha | ].
  apply existsb_exists.
  exists (W', Field_code_id_of_call_witness, Node_code_id id).
  split; [ exact Hcode' | ].
  rewrite !node_eqb_refl, field_eqb_refl. reflexivity.
Qed.

Theorem run_callee_used : run_callee_used_statement.
Proof.
  intros flag is_local u e T n s ap f Hlocal Hfrag Hc Hlrs Hrun Hap Hf.
  exact (run_callee_used_sol flag is_local u e T n s ap f Hlocal Hfrag
           (check_closed_sound is_local _ _ Hc)
           (FlambdaReaperLocalFieldsProofs.check_local_reads_used_sound
              is_local _ _ Hlrs)
           Hrun Hap Hf).
Qed.

Theorem run_closure_usage : run_closure_usage_statement.
Proof.
  intros flag is_local u e T n s ap f v id slots Hlocal Hfrag Hc Hlrs Hrun
    Hap Hf Hv Hclo.
  exact (run_closure_usage_sol flag is_local u e T n s ap f v id slots Hlocal
           Hfrag (check_closed_sound is_local _ _ Hc)
           (FlambdaReaperLocalFieldsProofs.check_local_reads_used_sound
              is_local _ _ Hlrs)
           Hrun Hap Hf Hv Hclo).
Qed.

Theorem run_partial_usage : run_partial_usage_statement.
Proof.
  intros flag is_local u e T n s ap f cl applied aa id slots Hlocal Hfrag Hc
    Hlrs Hrun Hap Hf Hv Hclo.
  exact (run_partial_usage_sol flag is_local u e T n s ap f cl applied aa id
           slots Hlocal Hfrag (check_closed_sound is_local _ _ Hc)
           (FlambdaReaperLocalFieldsProofs.check_local_reads_used_sound
              is_local _ _ Hlrs)
           Hrun Hap Hf Hv Hclo).
Qed.
