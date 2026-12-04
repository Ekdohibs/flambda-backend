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

(* The preparation of the code of the unit in the induction of the
   relation of the two runs (FlambdaReaperUnboxingRefinesWithin10SimProofs.v,
   [step_prepare_bindings]), where the first rebuild deletes the last
   parameters of code. Nothing here needs review.

   The induction relates the code deps of the two runs by renaming
   ([cds_rel]: that of the unit is that of the first rebuilt unit,
   renamed). Where the first rebuild deletes the last parameters and
   results of code, the code dep of the first rebuilt unit, renamed, is
   that of the unit with them left out ([cd_le] of
   FlambdaReaperUnboxingRefinesWithin15SimProofs.v); [cds_le] relates the
   code deps so ([cds_rel_le]: the renaming is such a relation). The
   bindings of code that keeps its calling convention, or whose decisions
   keep the first parameters and delete the others ([le_binding]), not
   tupled, are those that the first rebuild gives ([rbind_cc],
   [rebuild_bindings_cc_le]), and their preparation keeps the relation
   with [cds_le] ([step_prepare_bindings_le]): code that keeps its calling
   convention is prepared alike in both runs ([prepare_code_cc_kept],
   [step_prepare_code]); code whose last parameters are deleted is
   prepared with fewer nodes in the first rebuilt unit
   ([step_prepare_code_rebuilt]); unused code is prepared in the unit
   alone.

   The end of the induction with the facts of the first run moved by a
   position map (FlambdaReaperUnboxingRefinesWithin14Spec.move_positions),
   as a deletion before a kept parameter asks: where every fact of the
   first run, moved ([move_fact]) and renamed, is one of the unit up to
   poison, the moved facts, renamed, are within the unit's
   ([sim_facts_within_moved], from [sim_facts_within] of the moved list:
   [move_positions_of_list]). *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaPrimitiveModel FlambdaMapSpec FlambdaMapProofs
  FlambdaReaperGraphSpec FlambdaReaperTraversal
  FlambdaReaperSolution FlambdaReaperSolutionProofs FlambdaReaperRebuild
  FlambdaReaperCallingConventions FlambdaReaperUnboxingRefinesWithin2Spec
  FlambdaReaperUnboxingRefinesWithin3Spec
  FlambdaReaperUnboxingRefinesWithin4Spec
  FlambdaReaperUnboxingRefinesWithin4SimProofs
  FlambdaReaperUnboxingRefinesWithin10PoisProofs
  FlambdaReaperUnboxingRefinesWithin10SimProofs
  FlambdaReaperUnboxingRefinesWithin14Spec
  FlambdaReaperUnboxingRefinesWithin15SimProofs.
Import ListNotations.

(* ======================================================================== *)
(* The code deps of the two runs                                           *)
(* ======================================================================== *)

Lemma cd_le_rename (r : list (node * node)) (cd1 : code_dep) :
  cd_le r cd1 (rename_cd r cd1).
Proof.
  unfold cd_le, rename_cd. cbn [cd_params cd_my_closure cd_return cd_exn
    cd_known_arity_call_witness cd_unknown_arity_call_witnesses].
  rewrite <- (length_map (renamed r) (cd_params cd1)),
    <- (length_map (renamed r) (cd_return cd1)), !firstn_all.
  repeat split; reflexivity.
Qed.

Lemma cd_le_ext (r r' : list (node * node)) (k : positive)
    (cd1 cd : code_dep) :
  ext r r' k -> all_below k (cd_nodes cd1) -> cd_le r cd1 cd ->
  cd_le r' cd1 cd.
Proof.
  intros He Hb (H1 & H2 & H3 & H4 & H5 & H6).
  pose proof (rename_cd_ext r r' k cd1 He Hb) as E.
  unfold rename_cd in E. injection E as E1 E2 E3 E4 E5 E6.
  unfold cd_le. rewrite E1, E2, E3, E4, E5, E6.
  repeat split; assumption.
Qed.

(* The code deps of the two runs: that of the first rebuilt unit, renamed,
   is that of the unit with the last parameters and results left out. *)
Definition cds_le (r : list (node * node)) (k : positive)
    (cds1 cds : finite_map code_dep) : Prop :=
  ∀ id cd1, lookup id cds1 = Some cd1 ->
    (∃ cd, lookup id cds = Some cd ∧ cd_le r cd1 cd)
    ∧ all_below k (cd_nodes cd1).

Lemma cds_le_ext (r r' : list (node * node)) (k k' : positive)
    (cds1 cds : finite_map code_dep) :
  ext r r' k -> (k <= k')%positive -> cds_le r k cds1 cds ->
  cds_le r' k' cds1 cds.
Proof.
  intros He Hk H id cd1 L. destruct (H id cd1 L) as [(cd & L' & Hle) B].
  split; [ exists cd; split; [ exact L' | exact (cd_le_ext _ _ _ _ _ He B Hle) ]
         | exact (all_below_mono _ _ _ Hk B) ].
Qed.

Lemma cds_rel_le (r : list (node * node)) (k : positive)
    (cds1 cds : finite_map code_dep) :
  cds_rel r k cds1 cds -> cds_le r k cds1 cds.
Proof.
  intros H id cd1 L. destruct (H id cd1 L) as [L' B].
  split; [ exists (rename_cd r cd1); split; [ exact L' | apply cd_le_rename ]
         | exact B ].
Qed.

(* ======================================================================== *)
(* The bindings of code                                                     *)
(* ======================================================================== *)

Section UnitLe.

Variable F : facts.
Variable sol : solution.
Variable cc : node -> bool.
Variable cds : finite_map code_dep.
Variable pdc : bool.
Variable ucids : list code_id.
Variable codes : finite_map code_metadata.
Variable ff : positive.
Variable AP : node -> Prop.

(* The binding of the first rebuild at the place of a binding of code. *)
Definition rbind_cc (b : static_binding) : static_binding :=
  match b with
  | Bind_code id c =>
    if is_code_id_used sol id
    then
      Bind_code id (rebuild_code_cc F sol cc cds pdc ucids codes ff None id c)
    else Bind_deleted_code id
  | Bind_deleted_code _ | Bind_symbol _ _ => b
  end.

(* A binding of code that keeps its calling convention, or whose first
   rebuild keeps its first parameters and deletes the others, not
   tupled; or of deleted code. *)
Definition le_binding (b : static_binding) : Prop :=
  match b with
  | Bind_code id (Code params mc rk ek md body) =>
    cm_is_tupled md = false
    ∧ (code_calling_convention_change sol cc cds ucids id md
       = Not_changing_calling_convention
       ∨ ∃ (ks : list flambda_kind) (m : nat) (rd : list param_decision),
           code_calling_convention_change sol cc cds ucids id md
           = Changing_calling_convention (map Keep ks ++ repeat Delete m) rd)
  | Bind_deleted_code _ => True
  | Bind_symbol _ _ => False
  end.

Lemma rebuild_bindings_cc_le (en : rebuild_env) (bs : list static_binding) :
  Forall le_binding bs ->
  flat_map (rebuild_binding_cc F sol cc cds pdc ucids codes ff None en) bs
  = map rbind_cc bs.
Proof.
  induction 1 as [ | b bs Hb _ IH]; [ reflexivity | ].
  cbn [flat_map map]. rewrite IH.
  destruct b as [id c | id | s const]; cbn in Hb; try contradiction;
    cbn [rebuild_binding_cc rbind_cc]; [ destruct (is_code_id_used sol id) | ];
    reflexivity.
Qed.

Lemma prepare_code_cc_kept (id : code_id) (params : list variable)
    (mc : variable) (rk ek : continuation) (md : code_metadata) (body : expr)
    (a : acc) :
  code_calling_convention_change sol cc cds ucids id md
  = Not_changing_calling_convention ->
  prepare_code id
    (rebuild_code_cc F sol cc cds pdc ucids codes ff None id
       (Code params mc rk ek md body)) a
  = prepare_code id (Code params mc rk ek md body) a.
Proof.
  intros Hch. cbn [rebuild_code_cc]. rewrite Hch. reflexivity.
Qed.

Lemma step_prepare_bindings_le (bs : list static_binding) :
  ∀ (r : list (node * node)) (a1 a : acc),
    sim sol AP (acc_code_deps a1) (acc_code_deps a) r a1 a ->
    acc_apply_deps a1 = [] -> acc_closure_deps a1 = [] ->
    cds_le r (acc_next a1) (acc_code_deps a1) (acc_code_deps a) ->
    (∀ id, lookup id (acc_code_deps a) = None ->
       lookup id (acc_code_deps a1) = None) ->
    Forall le_binding bs ->
    NoDup (flat_map code_ids_bound bs) ->
    (∀ id, id ∈ flat_map code_ids_bound bs ->
       lookup id (acc_code_deps a) = None) ->
    ∃ r',
      stepped sol AP
        (acc_code_deps (List.fold_left (fun a b => prepare_binding b a)
                          (map rbind_cc bs) a1))
        (acc_code_deps (List.fold_left (fun a b => prepare_binding b a)
                          bs a))
        r a1 r'
        (List.fold_left (fun a b => prepare_binding b a) (map rbind_cc bs)
           a1)
        (List.fold_left (fun a b => prepare_binding b a) bs a)
      ∧ acc_apply_deps (List.fold_left (fun a b => prepare_binding b a)
                          (map rbind_cc bs) a1) = []
      ∧ acc_closure_deps (List.fold_left (fun a b => prepare_binding b a)
                            (map rbind_cc bs) a1) = []
      ∧ cds_le r'
          (acc_next (List.fold_left (fun a b => prepare_binding b a)
                       (map rbind_cc bs) a1))
          (acc_code_deps (List.fold_left (fun a b => prepare_binding b a)
                            (map rbind_cc bs) a1))
          (acc_code_deps (List.fold_left (fun a b => prepare_binding b a)
                            bs a)).
Proof.
  induction bs as [ | b bs IH];
    intros r a1 a Hs Ha Hc Hcds Hdom Hpl Hnd Hfresh.
  - exists r. split; [ apply stepped_refl; exact Hs | auto ].
  - apply Forall_cons_iff in Hpl as [Hb Hpl].
    cbn [flat_map] in Hnd, Hfresh.
    pose proof (NoDup_app_remove_l _ _ Hnd) as Hnd'.
    assert (Hfresh' : ∀ id, id ∈ flat_map code_ids_bound bs ->
                       lookup id (acc_code_deps a) = None)
      by (intros id Hid; apply Hfresh, in_or_app; right; exact Hid).
    cbn [map List.fold_left].
    destruct b as [id c | id | s const]; cbn in Hb; [ | | contradiction ].
    + assert (Hid : lookup id (acc_code_deps a) = None)
        by (apply Hfresh; left; reflexivity).
      assert (Hnot : ∀ id', id' ∈ flat_map code_ids_bound bs -> id' <> id).
      { intros id' Hid' ->. cbn [code_ids_bound app] in Hnd.
        apply NoDup_cons_iff in Hnd as [Hn _]. exact (Hn Hid'). }
      cbn [rbind_cc]. destruct (is_code_id_used sol id) eqn:Eu;
        cbn [prepare_binding].
      * (* The code prepared in both runs. *)
        assert (Hprep : ∃ r1 b1 b cd1 cd,
                   prepare_code id
                     (rebuild_code_cc F sol cc cds pdc ucids codes ff None id
                        c) a1
                   = add_code_dep id cd1 b1
                   ∧ prepare_code id c a = add_code_dep id cd b
                   ∧ stepped sol AP (acc_code_deps a1) (acc_code_deps a) r
                       a1 r1 b1 b
                   ∧ all_below (acc_next b1) (cd_nodes cd1)
                   ∧ cd_le r1 cd1 cd).
        { destruct c as [params mc rk ek md body].
          destruct Hb as [Ht [Hch | (ks & m & rd & Hch)]].
          - rewrite prepare_code_cc_kept by exact Hch.
            destruct (step_prepare_code sol AP (acc_code_deps a1)
                        (acc_code_deps a) r a1 a id
                        (Code params mc rk ek md body) Hs)
              as (r1 & b1 & b & cd1 & E1 & E0 & S1 & Hbcd).
            exists r1, b1, b, cd1, (rename_cd r1 cd1).
            exact (conj E1 (conj E0 (conj S1 (conj Hbcd
                     (cd_le_rename r1 cd1))))).
          - exact (step_prepare_code_rebuilt sol AP (acc_code_deps a1)
                     (acc_code_deps a) r a1 a F sol cc cds pdc ucids codes ff
                     id params mc rk ek md body ks m rd Hs Hch Ht). }
        destruct Hprep as (r1 & b1 & b & cd1 & cd & E1 & E0 & (Hs1 & He1 & Hk1)
                           & Hbcd & Hle).
        destruct (prepare_code_keeps id
                    (rebuild_code_cc F sol cc cds pdc ucids codes ff None id c)
                    a1)
          as (cd1' & b1' & E1' & K1).
        rewrite E1 in E1'. destruct K1 as (_ & Ka1 & Kc1).
        pose proof (f_equal acc_apply_deps E1') as Ea1.
        pose proof (f_equal acc_closure_deps E1') as Ec1. cbn in Ea1, Ec1.
        rewrite E1, E0.
        assert (Ha1 : acc_apply_deps b1 = []) by congruence.
        assert (Hc1 : acc_closure_deps b1 = []) by congruence.
        pose proof (sim_cds1 _ _ _ _ _ _ _ Hs1) as Ecd1.
        pose proof (sim_cds _ _ _ _ _ _ _ Hs1) as Ecd.
        pose proof (sim_add_code_dep sol AP _ _ r1 b1 b id cd1 cd
                      Hs1 Ha1 Hc1) as Hs2.
        destruct (IH r1 (add_code_dep id cd1 b1) (add_code_dep id cd b) Hs2
                    Ha1 Hc1)
          as (r2 & S2 & R2).
        -- intros id' cd' L. cbn [acc_code_deps add_code_dep] in L |- *.
           rewrite lookup_cons in L |- *.
           destruct (Pos.eqb id' id).
           ++ injection L as <-.
              split; [ exists cd; split; [ reflexivity | exact Hle ]
                     | exact Hbcd ].
           ++ rewrite Ecd1 in L. rewrite Ecd.
              exact (cds_le_ext _ _ _ _ _ _ He1 Hk1 Hcds id' cd' L).
        -- intros id' L. cbn [acc_code_deps add_code_dep] in L |- *.
           rewrite lookup_cons in L |- *.
           destruct (Pos.eqb id' id); [ discriminate L | ].
           rewrite Ecd1. rewrite Ecd in L. exact (Hdom id' L).
        -- exact Hpl.
        -- exact Hnd'.
        -- intros id' Hid'. cbn [acc_code_deps add_code_dep].
           rewrite lookup_cons.
           destruct (Pos.eqb id' id) eqn:E;
             [ apply Pos.eqb_eq in E; exfalso; exact (Hnot id' Hid' E) | ].
           rewrite Ecd. exact (Hfresh' id' Hid').
        -- exists r2. split; [ | exact R2 ].
           refine (stepped_compose _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ S2).
           split; [ exact Hs2 | split; [ exact He1 | cbn; exact Hk1 ] ].
      * destruct (prepare_code_keeps id c a) as (cd & b & -> & (G & _ & _)).
        pose proof G as (_ & _ & _ & _ & Gcd & _).
        assert (Hs1 : sim sol AP (acc_code_deps a1)
                        (acc_code_deps (add_code_dep id cd b)) r a1
                        (add_code_dep id cd b)).
        { apply (sim_add_code_dep_unit sol AP (acc_code_deps a1)
                   (acc_code_deps a)); [ | exact Ha | exact Hc ].
          eapply sim_cds_any; [ eapply sim_grow; [ exact Hs | exact G ]
                              | exact Ha | exact Hc | reflexivity | ].
          exact Gcd. }
        assert (Hid1 : lookup id (acc_code_deps a1) = None)
          by exact (Hdom id Hid).
        destruct (IH r a1 (add_code_dep id cd b) Hs1 Ha Hc) as (r2 & S2 & R2).
        -- intros id' cd' L. cbn [acc_code_deps add_code_dep].
           rewrite lookup_cons.
           destruct (Pos.eqb id' id) eqn:E;
             [ apply Pos.eqb_eq in E; subst id'; congruence | ].
           rewrite Gcd. exact (Hcds id' cd' L).
        -- intros id' L. cbn [acc_code_deps add_code_dep] in L.
           rewrite lookup_cons in L.
           destruct (Pos.eqb id' id); [ discriminate L | ].
           rewrite Gcd in L. exact (Hdom id' L).
        -- exact Hpl.
        -- exact Hnd'.
        -- intros id' Hid'. cbn [acc_code_deps add_code_dep].
           rewrite lookup_cons.
           destruct (Pos.eqb id' id) eqn:E;
             [ apply Pos.eqb_eq in E; exfalso; exact (Hnot id' Hid' E) | ].
           rewrite Gcd. exact (Hfresh' id' Hid').
        -- exists r2. split; [ exact S2 | exact R2 ].
    + cbn [rbind_cc prepare_binding].
      exact (IH r a1 a Hs Ha Hc Hcds Hdom Hpl Hnd' Hfresh').
Qed.

End UnitLe.

(* ======================================================================== *)
(* The facts moved                                                          *)
(* ======================================================================== *)

(* A fact with the position of its argument moved by the map of its call
   witness, or that of its parameter by the map of its witness. *)
Definition move_fact (pm : position_map) (g : fact) : fact :=
  match g with
  | Fact_argument a i w => Fact_argument a (moved pm w i) w
  | Fact_parameter b i t => Fact_parameter b (moved pm b i) t
  | _ => g
  end.

Lemma move_positions_of_list (pm : position_map) (L : list fact) :
  move_positions pm (facts_of_list L) = facts_of_list (map (move_fact pm) L).
Proof.
  unfold move_positions, facts_of_list.
  cbn [f_alias f_use f_accessor f_constructor f_argument f_parameter
       f_propagate f_alias_if_any_source f_any_usage f_any_source
       f_any_source_if_used f_zero_alloc_source].
  f_equal; induction L as [ | g L IH]; try reflexivity;
    destruct g; cbn [map flat_map move_fact app]; rewrite ?IH; reflexivity.
Qed.

(* [sim_facts_within] of FlambdaReaperUnboxingRefinesWithin10SimProofs.v
   with the facts of the first run moved: where each fact of the first
   run, moved and renamed, is one of the unit up to poison, the moved
   facts, renamed, are within the unit's up to poison. *)
Lemma sim_facts_within_moved (is_local : field -> bool) (T : tables)
    (L1 L : list fact) (r : list (node * node)) (AP : node -> Prop)
    (pm : position_map) :
  closed is_local (graph_of_facts (facts_of_list L)) (solution_of_tables T)
  ->
  (∀ g, g ∈ L1 ->
     fact_ok (solution_of_tables T) AP (rename_fact r (move_fact pm g)) L) ->
  facts_within_poison (facts_of_list L) T
    (rename_facts r (move_positions pm (facts_of_list L1)))
  = true.
Proof.
  intros HS Hok. rewrite move_positions_of_list.
  apply (sim_facts_within is_local T (map (move_fact pm) L1) L r AP HS).
  intros g Hg. apply in_map_iff in Hg as (g0 & <- & Hg0).
  exact (Hok g0 Hg0).
Qed.
